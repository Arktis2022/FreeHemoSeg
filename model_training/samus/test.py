"""LEGACY EXAMPLE: use model_training/train_r1.py and samus/combo_test.py for R1.

Evaluate a fine-tuned SAMUS checkpoint on a held-out test split.

Computes lesion segmentation Dice (DSC) using the point-prompted mask
prediction, and saves a handful of example predictions for visual sanity
checking.

Usage:
    python test.py --checkpoint checkpoints/samus_run/best_*.pth \
        --data_path .../Fetal_nesvor_fake --split test --sam_ckpt checkpoints/sam_vit_b_01ec64.pth \
        --out_dir output/samus
"""

import argparse
import json
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from dataset import LesionSegDataset
from models.segment_anything_samus.build_sam_us import samus_model_registry


def dice_score(pred_binary, gt_binary):
    intersect = (pred_binary * gt_binary).sum()
    denom = pred_binary.sum() + gt_binary.sum()
    if denom == 0:
        return None
    return float(2 * intersect / denom)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True,
                         help="Fine-tuned Samus state_dict to evaluate (overrides --sam_ckpt weights)")
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--encoder_input_size", type=int, default=256)
    parser.add_argument("--low_image_size", type=int, default=128)
    parser.add_argument("--vit_name", default="vit_b")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--gpu_id", default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda")

    class ModelArgs:
        encoder_input_size = args.encoder_input_size

    model = samus_model_registry[args.vit_name](args=ModelArgs(), checkpoint=args.checkpoint)
    model.to(device).eval()

    dataset = LesionSegDataset(args.data_path, args.split, img_size=args.encoder_input_size,
                                low_res_size=args.low_image_size)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)
    print(f"Evaluating {len(dataset)} slices from split '{args.split}'...")

    example_dir = os.path.join(args.out_dir, "example_predictions")
    os.makedirs(example_dir, exist_ok=True)
    n_examples_saved = 0
    dices = []

    with torch.no_grad():
        for batch in loader:
            imgs = batch["image"].to(dtype=torch.float32, device=device)
            low_mask = batch["low_mask"].to(dtype=torch.float32, device=device)
            coords = torch.as_tensor(batch["pt"], dtype=torch.float32, device=device)
            labels = torch.as_tensor(batch["p_label"], dtype=torch.int, device=device)
            if coords.dim() == 2:
                coords, labels = coords[None, :, :], labels[None, :]

            pred = model(imgs, (coords, labels))
            prob = torch.sigmoid(pred["low_res_logits"]).squeeze().cpu().numpy()
            pred_binary = (prob >= 0.5).astype(np.uint8)
            gt_binary = (low_mask.squeeze().cpu().numpy() > 0).astype(np.uint8)

            d = dice_score(pred_binary, gt_binary)
            if d is not None:
                dices.append(d)

            if n_examples_saved < 8 and gt_binary.sum() > 0:
                name = batch["image_name"][0]
                Image.fromarray((prob * 255).clip(0, 255).astype(np.uint8)).save(
                    os.path.join(example_dir, f"{name}_prob.png"))
                Image.fromarray((pred_binary * 255).astype(np.uint8)).save(
                    os.path.join(example_dir, f"{name}_pred_mask.png"))
                Image.fromarray((gt_binary * 255).astype(np.uint8)).save(
                    os.path.join(example_dir, f"{name}_gt_mask.png"))
                n_examples_saved += 1

    results = {
        "checkpoint": args.checkpoint,
        "split": args.split,
        "n_slices": len(dataset),
        "segmentation_dsc_mean": float(np.mean(dices)) if dices else None,
        "segmentation_dsc_n_slices": len(dices),
    }
    with open(os.path.join(args.out_dir, "test_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    print(f"Saved metrics + {n_examples_saved} example predictions to {args.out_dir}")


if __name__ == "__main__":
    main()
