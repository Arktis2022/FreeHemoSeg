"""LEGACY EXAMPLE: use model_training/train_r1.py and samus/combo_test.py for R1.

Evaluate a trained VM-Unet checkpoint on the held-out good/bad test slices.

Computes slice-level diagnostic metrics (AUROC, sensitivity/specificity at
the configured threshold) using each slice's peak heatmap value as its
anomaly score, and lesion segmentation Dice (DSC) on hemorrhage-positive
("bad") slices by thresholding the heatmap.

Usage:
    python test.py --checkpoint runs/vmunet_fake/checkpoints/latest.pth \
        --good_dir .../test/good/good --good_seg_dir ... --good_key_seg_dir ... --good_mask_dir ... \
        --bad_dir .../test/bad/bad --bad_seg_dir ... --bad_key_seg_dir ... --bad_mask_dir ... --bad_roi_dir ... \
        --out_dir output/vmunet
"""

import argparse
import json
import os

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import RealDataset
from models.vmunet.vmunet import VMUNet


def dice_score(pred_binary, gt_binary):
    intersect = (pred_binary * gt_binary).sum()
    denom = pred_binary.sum() + gt_binary.sum()
    if denom == 0:
        return None  # no lesion predicted or present; excluded from the mean
    return float(2 * intersect / denom)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--good_dir", required=True)
    parser.add_argument("--good_seg_dir", required=True)
    parser.add_argument("--good_key_seg_dir", required=True)
    parser.add_argument("--good_mask_dir", required=True)
    parser.add_argument("--bad_dir", required=True)
    parser.add_argument("--bad_seg_dir", required=True)
    parser.add_argument("--bad_key_seg_dir", required=True)
    parser.add_argument("--bad_mask_dir", required=True)
    parser.add_argument("--bad_roi_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--input_channels", type=int, default=3)
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--gpu_id", default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    os.makedirs(args.out_dir, exist_ok=True)

    model = VMUNet(input_channels=args.input_channels, num_classes=args.num_classes)
    state_dict = torch.load(args.checkpoint, map_location="cpu")
    if "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    # Some checkpoints were saved after running thop's cal_params_flops
    # profiler, which attaches non-parameter "total_ops"/"total_params"
    # buffers to every module via forward hooks. These aren't real model
    # weights, so drop them before loading.
    state_dict = {k: v for k, v in state_dict.items()
                  if not (k.endswith("total_ops") or k.endswith("total_params"))}
    model.load_state_dict(state_dict)
    model = model.cuda().eval()

    tf = transforms.Compose([transforms.ToTensor()])

    good_dataset = RealDataset(args.good_dir, args.good_seg_dir, args.good_key_seg_dir,
                                args.good_mask_dir, roi_dir=None, img_size=args.img_size, transform=tf)
    bad_dataset = RealDataset(args.bad_dir, args.bad_seg_dir, args.bad_key_seg_dir,
                               args.bad_mask_dir, roi_dir=args.bad_roi_dir, img_size=args.img_size, transform=tf)

    good_loader = DataLoader(good_dataset, batch_size=1, shuffle=False, num_workers=4)
    bad_loader = DataLoader(bad_dataset, batch_size=1, shuffle=False, num_workers=4)

    scores, labels, dices = [], [], []
    example_dir = os.path.join(args.out_dir, "example_predictions")
    os.makedirs(example_dir, exist_ok=True)
    n_examples_saved = 0

    with torch.no_grad():
        print(f"Evaluating {len(good_dataset)} good (normal) slices...")
        for img, seg, key_seg, mask, img_path in good_loader:
            img = img.cuda().repeat_interleave(3, dim=1)
            out = model(img)
            hemorrhage_prob = out[:, 1:2, :, :].squeeze().cpu().numpy()
            scores.append(float(hemorrhage_prob.max()))
            labels.append(0)

        print(f"Evaluating {len(bad_dataset)} bad (GMH-IVH) slices...")
        for img, seg, key_seg, mask, roi, img_path in bad_loader:
            img_gpu = img.cuda().repeat_interleave(3, dim=1)
            out = model(img_gpu)
            hemorrhage_prob = out[:, 1:2, :, :].squeeze().cpu().numpy()
            scores.append(float(hemorrhage_prob.max()))
            labels.append(1)

            gt = (roi.squeeze().numpy() > 0).astype(np.uint8)
            pred_binary = (hemorrhage_prob >= args.threshold).astype(np.uint8)
            d = dice_score(pred_binary, gt)
            if d is not None:
                dices.append(d)

            if n_examples_saved < 8:
                heat = (hemorrhage_prob * 255).clip(0, 255).astype(np.uint8)
                Image.fromarray(heat).save(
                    os.path.join(example_dir, f"{os.path.basename(img_path[0])}_heatmap.png"))
                Image.fromarray((pred_binary * 255).astype(np.uint8)).save(
                    os.path.join(example_dir, f"{os.path.basename(img_path[0])}_pred_mask.png"))
                Image.fromarray((gt * 255).astype(np.uint8)).save(
                    os.path.join(example_dir, f"{os.path.basename(img_path[0])}_gt_mask.png"))
                n_examples_saved += 1

    scores, labels = np.array(scores), np.array(labels)
    auroc = roc_auc_score(labels, scores)

    pred_positive = scores >= args.threshold
    tp = int(((pred_positive == 1) & (labels == 1)).sum())
    fn = int(((pred_positive == 0) & (labels == 1)).sum())
    tn = int(((pred_positive == 0) & (labels == 0)).sum())
    fp = int(((pred_positive == 1) & (labels == 0)).sum())
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")

    results = {
        "checkpoint": args.checkpoint,
        "n_good_slices": len(good_dataset),
        "n_bad_slices": len(bad_dataset),
        "threshold": args.threshold,
        "slice_level_auroc": float(auroc),
        "slice_level_sensitivity": sensitivity,
        "slice_level_specificity": specificity,
        "confusion_matrix": {"tp": tp, "fn": fn, "tn": tn, "fp": fp},
        "segmentation_dsc_mean": float(np.mean(dices)) if dices else None,
        "segmentation_dsc_n_slices": len(dices),
    }

    with open(os.path.join(args.out_dir, "test_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    print(f"Saved metrics + {n_examples_saved} example predictions to {args.out_dir}")


if __name__ == "__main__":
    main()
