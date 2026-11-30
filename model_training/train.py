"""Train VM-UNet or SAMUS: python -m model_training.train --help."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .data import STAGES, TrainingDataset, make_plan, read_manifest


def train(args):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from .models import build_model, load_checkpoint

    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError("Output is nonempty; choose a new run directory or use --resume")
    if not Path(args.pretrained).is_file():
        raise FileNotFoundError(args.pretrained)
    records = read_manifest(args.manifest)
    config = STAGES[args.stage]
    plan = make_plan(len(records), args.stage)
    settings = {"stage": args.stage, "manifest": str(Path(args.manifest).resolve()),
                "pretrained": str(Path(args.pretrained).resolve()),
                "num_records": len(records), **config}
    output.mkdir(parents=True, exist_ok=True)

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
        if checkpoint["settings"] != settings:
            raise ValueError("Resume requires the same stage, manifest, and training settings")
        plan = checkpoint["sampling_plan"]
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
        dataset = TrainingDataset(records, args.stage, plan["epochs"][epoch])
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
                      "settings": settings, "sampling_plan": plan,
                      "step": steps, "examples": examples, "completed_epochs": epoch + 1,
                      "torch_rng_state": torch.get_rng_state(),
                      "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
        if scheduler is not None:
            checkpoint["scheduler_state_dict"] = scheduler.state_dict()
        # Save at epoch boundaries so resume starts with the next complete epoch.
        temporary = checkpoint_path.with_suffix(".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(checkpoint_path)
        event = {"epoch": epoch + 1, "step": steps, "examples": examples, "loss": float(np.mean(losses)),
                 "learning_rate": optimizer.param_groups[0]["lr"]}
        with (output / "train.jsonl").open("a") as log:
            log.write(json.dumps(event) + "\n")
        print(json.dumps(event), flush=True)
    if steps != config["updates"]:
        raise RuntimeError(f"Expected {config['updates']} optimizer updates; observed {steps}")
    return {"stage": args.stage, "steps": steps, "examples": examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="JSON records: synthetic_image, lesion_mask, normal_image")
    parser.add_argument("--stage", choices=("vm", "sam"), required=True)
    parser.add_argument("--pretrained", required=True, help="VMamba-small or SAM ViT-B initialization checkpoint")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="Continue from the last completed epoch")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    train(args)


if __name__ == "__main__":
    main()
