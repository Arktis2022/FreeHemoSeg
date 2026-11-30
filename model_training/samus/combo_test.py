"""Image-only R1 VM-UNet + SAMUS inference, with optional reference-mask scoring.

From the repository root:
python -m model_training.samus.combo_test --image-dir images \
  --vmunet-checkpoint vm_last.pt --samus-checkpoint sam_last.pt --output-dir outputs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# Also support `python model_training/samus/combo_test.py`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from PIL import Image
from model_training.r1_data import sha256
from model_training.r1_inference import binary_mask, predict, prepare_image
from model_training.r1_models import build_model, restore_model


def dice_score(prediction, target):
    prediction, target = np.asarray(prediction, dtype=bool), np.asarray(target, dtype=bool)
    denominator = int(prediction.sum() + target.sum())
    return float(2 * np.count_nonzero(prediction & target) / denominator) if denominator else None


def run(args):
    import torch
    image_dir, output = Path(args.image_dir).resolve(), Path(args.output_dir).resolve()
    files = sorted(image_dir.glob("*.png"))
    if not files:
        raise ValueError("--image-dir must contain grayscale PNG slices")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose a new output directory; existing inference outputs are preserved")
    case_map = {}
    if args.manifest:
        manifest = json.loads(Path(args.manifest).read_text())
        for record in manifest["records"]:
            name = record["image"]
            if name in case_map:
                raise ValueError("Duplicate image in case mapping manifest")
            case_map[name] = str(record["case_id"])
        if set(case_map) != {p.name for p in files}:
            raise ValueError("Case mapping must cover each input PNG exactly once")
    checkpoint_sha256 = {"vm": sha256(args.vmunet_checkpoint),
                         "sam": sha256(args.samus_checkpoint)}
    vm = build_model("vm", device=args.device)
    sam = build_model("sam", device=args.device)
    restore_model(vm, args.vmunet_checkpoint)
    restore_model(sam, args.samus_checkpoint)
    vm.eval()
    sam.eval()
    output.mkdir(parents=True, exist_ok=True)
    for folder in ("vm_probabilities", "sam_probabilities", "masks"):
        (output / folder).mkdir()
    rows = []
    for path in files:
        vm_image, sam_image = prepare_image(path)
        coarse, refined, coords = predict(vm, sam, vm_image[None].to(args.device), sam_image[None].to(args.device))
        coarse, refined = coarse[0].cpu().numpy().astype(np.float32), refined[0].cpu().numpy().astype(np.float32)
        # Probabilities retain float32 precision for downstream evaluation.
        np.save(output / "vm_probabilities" / (path.stem + ".npy"), coarse)
        np.save(output / "sam_probabilities" / (path.stem + ".npy"), refined)
        mask = binary_mask(refined, args.samus_threshold)
        Image.fromarray(mask.astype(np.uint8) * 255).save(output / "masks" / path.name)
        row = {"image": path.name, "image_sha256": sha256(path), "case_id": case_map.get(path.name),
               "vm_probability": f"vm_probabilities/{path.stem}.npy",
               "sam_probability": f"sam_probabilities/{path.stem}.npy",
               "vm_max_score": float(coarse.max()), "prompt_xy": coords[0, 0].cpu().tolist()}
        if args.mask_dir:
            target_path = Path(args.mask_dir) / path.name
            with Image.open(target_path) as target_image:
                target = np.asarray(target_image.convert("L").resize((256, 256), Image.Resampling.NEAREST)) > 0
            row["sam_fixed_threshold_dice"] = dice_score(mask, target)
            row["vm_fixed_threshold_dice"] = dice_score(binary_mask(coarse, args.vmunet_threshold), target)
        rows.append(row)
    case_scores = {}
    for row in rows:
        if row["case_id"] is not None:
            case_scores[row["case_id"]] = max(case_scores.get(row["case_id"], -1), row["vm_max_score"])
    result = {"schema_version": 1, "algorithm": "VM_single_forward_SAM_hflip_probability_mean2",
              "image_resampling": {"vm": "bicubic", "sam": "bilinear", "reference": "nearest"},
              "checkpoint_sha256": checkpoint_sha256,
              "grid": [256, 256], "sam_threshold": args.samus_threshold,
              "vmunet_threshold": args.vmunet_threshold, "mask_comparison": ">",
              "threshold_scope": "fixed automatic mask; not cohort-optimized best Dice",
              "case_score_scope": "maximum across the supplied retained slices only",
              "records": rows, "case_max_scores": case_scores}
    (output / "predictions.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved {len(rows)} slices and float32 probability maps to {output}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", "--bad_dir", dest="image_dir", required=True)
    parser.add_argument("--vmunet-checkpoint", "--vmunet_checkpoint", dest="vmunet_checkpoint", required=True)
    parser.add_argument("--samus-checkpoint", "--samus_checkpoint", dest="samus_checkpoint", required=True)
    parser.add_argument("--output-dir", "--out_dir", dest="output_dir", required=True)
    parser.add_argument("--mask-dir", "--bad_roi_dir", dest="mask_dir", help="Optional same-named PNG masks; never used to generate prompts")
    parser.add_argument("--manifest", help="Optional JSON records with image filename and case_id")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samus-threshold", type=float, default=.3)
    parser.add_argument("--vmunet-threshold", "--vmunet_threshold", dest="vmunet_threshold", type=float, default=.3)
    args = parser.parse_args()
    if not (0 <= args.samus_threshold <= 1 and 0 <= args.vmunet_threshold <= 1):
        parser.error("Probability thresholds must be within [0,1]")
    run(args)


if __name__ == "__main__":
    main()
