"""Train the fixed-budget R1 model on an explicit, fixed synthetic PNG pool.

Run from the repository root: python -m model_training.train_r1 --help.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from .r1_data import R1Dataset, STAGES, freeze_inputs, make_plan, read_manifest, sha256, validate_plan


def train(args):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from .r1_models import build_model, load_checkpoint

    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError("Output is nonempty; choose a new run directory or use --resume")
    if not Path(args.pretrained).is_file():
        raise FileNotFoundError(args.pretrained)
    records = read_manifest(args.manifest)
    plan = (json.loads(Path(args.sampling_plan).read_text()) if args.sampling_plan
            else make_plan(len(records), args.stage, args.smoke))
    validate_plan(plan, len(records), args.stage, args.smoke)
    records = freeze_inputs(records, plan)
    config = STAGES[args.stage]
    budget = config["updates_per_batch"] if args.smoke else config["updates"]
    protocol = {
        "recipe": "R1_G02_fixed_pool", "stage": args.stage, "smoke": args.smoke,
        "manifest_sha256": sha256(args.manifest), "sampling_plan": plan,
        "pretrained_sha256": sha256(args.pretrained), "seed": config["seed"],
        "checkpoint_selection": "fixed final update", "optimizer_updates": budget,
        "batch_size": 8, "drop_last": False,
        "input_fingerprints": [{k: r[k] for k in r if k.endswith("_sha256")}
                               for r in records],
        "recipe_matches_private_source_order": "not asserted; requires the original ordered pool and plan",
    }
    signature = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    protocol["signature"] = signature
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / "training_protocol.json"
    if args.resume:
        if not protocol_path.is_file() or json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("Resume manifest, files, initialization, or sampling plan changed")
    else:
        protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
        (output / "sampling_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    if args.prepare_only:
        dataset = R1Dataset(records, args.stage, plan["epochs"][0])
        sample = dataset[0]
        result = {"prepared": True, "stage": args.stage, "updates": budget,
                  "first_sample_shapes": {k: list(v.shape) for k, v in sample.items()}}
        (output / "preparation.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
        return result

    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = build_model(args.stage, args.pretrained, args.device)
    if args.stage == "vm":
        from .vmunet.losses import FocalLoss
        criterion = FocalLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, betas=(.9, .999), eps=1e-8, weight_decay=.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-5)
    else:
        from .samus.losses import build_criterion
        criterion = build_criterion(args.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=.0005, betas=(.9, .999), eps=1e-8, weight_decay=0)
        scheduler = None
    start_epoch = steps = examples = 0
    checkpoint_path = output / (args.stage + "_last.pt")
    if args.resume:
        checkpoint = load_checkpoint(checkpoint_path)
        if checkpoint["metadata"]["signature"] != signature:
            raise ValueError("Checkpoint belongs to a different protocol")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch, steps, examples = checkpoint["completed_epochs"], checkpoint["step"], checkpoint["examples"]
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if torch.cuda.is_available() and checkpoint.get("cuda_rng_states"):
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
    model.train()
    for epoch in range(start_epoch, len(plan["epochs"])):
        dataset = R1Dataset(records, args.stage, plan["epochs"][epoch])
        loader = DataLoader(dataset, batch_size=8, shuffle=False, drop_last=False,
                            num_workers=args.workers, pin_memory=args.device.startswith("cuda"),
                            generator=torch.Generator().manual_seed(seed + 20261110 + epoch))
        losses = []
        for batch in loader:
            image = batch["image"].to(args.device, dtype=torch.float32)
            target = batch["mask" if args.stage == "vm" else "low_mask"].to(args.device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            if args.stage == "vm":
                prediction = model(image)
            else:
                points = (batch["coords"].to(args.device), batch["point_labels"].to(args.device))
                prediction = model(image, points)
            loss = criterion(prediction, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            steps += 1
            loss_value = loss.item()
            if args.stage == "vm":
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(batch["normal"].to(args.device)), torch.zeros_like(target))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite normal-image loss")
                loss.backward()
                optimizer.step()
                steps += 1
                loss_value += loss.item()
            losses.append(loss_value)
            examples += image.shape[0]
        if scheduler is not None:
            scheduler.step()
        checkpoint = {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                      "metadata": protocol, "step": steps, "examples": examples, "completed_epochs": epoch + 1,
                      "torch_rng_state": torch.get_rng_state(),
                      "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
        if scheduler is not None:
            checkpoint["scheduler_state_dict"] = scheduler.state_dict()
        # Save only at epoch boundaries, so resume has an unambiguous next batch.
        temporary = checkpoint_path.with_suffix(".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(checkpoint_path)
        event = {"epoch": epoch + 1, "step": steps, "examples": examples, "loss": float(np.mean(losses)),
                 "learning_rate": optimizer.param_groups[0]["lr"]}
        with (output / "train.jsonl").open("a") as log:
            log.write(json.dumps(event) + "\n")
        print(json.dumps(event), flush=True)
    if steps != budget:
        raise RuntimeError(f"Expected {budget} optimizer updates; observed {steps}")
    result = {"complete": True, "stage": args.stage, "smoke": args.smoke,
              "steps": steps, "examples": examples, "checkpoint_sha256": sha256(checkpoint_path)}
    (output / "training_complete.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Ordered JSON records: synthetic_image, lesion_mask, normal_image")
    parser.add_argument("--stage", choices=("vm", "sam"), required=True)
    parser.add_argument("--pretrained", required=True, help="Trusted official VMamba-small or SAM vit_b initialization")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--sampling-plan", help="Optional previously frozen stage-specific plan")
    parser.add_argument("--prepare-only", action="store_true", help="Validate inputs and first transformed sample without constructing a model")
    parser.add_argument("--resume", action="store_true", help="Continue an identical run from its last completed epoch")
    parser.add_argument("--smoke", action="store_true", help="One batch of 8; explicitly marked smoke, not an R1 model")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    train(args)


if __name__ == "__main__":
    main()
