"""Combine a VM-Unet checkpoint's heatmap with a fine-tuned SAMUS checkpoint
for refined GMH-IVH segmentation (FreeHemoSeg Stage 3 inference logic,
Figure 1D), and evaluate against the reference lesion masks.

For each GMH-IVH ("bad") test slice:
  1. Run VM-Unet to get a hemorrhage-probability heatmap.
  2. Take the coordinates of the heatmap's peak value as the point prompt
     (same convention used to train SAMUS: prompts.random_click/fixed_click
     convert an (row, col) location into (x, y) before feeding the SAM
     prompt encoder).
  3. Run SAMUS with that point prompt to get a refined segmentation mask.
  4. Compute Dice against the reference ROI mask, and compare against the
     VM-Unet-only thresholded-heatmap Dice for the same slice.

This mirrors the point-prompt derivation in the original
pipeline/pipeline_with_SAMUS_one_case.py (find_max_coords -> SAMUS), reimplemented
against this repo's cleaned-up vmunet/samus modules so any combination of
VM-Unet and SAMUS checkpoints can be evaluated together.

Both vmunet/ and samus/ define same-named modules (dataset.py, a top-level
`models` package), so they are loaded here via importlib from explicit file
paths rather than via sys.path package resolution, to avoid the two
shadowing each other.

Usage:
    python combo_test.py \
        --vmunet_checkpoint /path/to/vmunet_best.pth \
        --samus_checkpoint /path/to/samus_best.pth \
        --sam_ckpt /path/to/sam_vit_b_01ec64.pth \
        --bad_dir ... --bad_seg_dir ... --bad_key_seg_dir ... --bad_mask_dir ... --bad_roi_dir ... \
        --out_dir output/combo
"""

import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
VMUNET_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", "vmunet"))
SAMUS_DIR = THIS_DIR


def load_module_from_path(module_name, file_path, extra_sys_path=None):
    """Load a module by explicit file path under a private name, temporarily
    prepending `extra_sys_path` (e.g. so its own `import models...` resolves
    to the right sibling package) without polluting sys.modules under the
    generic name other same-named modules use."""
    old_path = list(sys.path)
    if extra_sys_path:
        sys.path.insert(0, extra_sys_path)
    try:
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path = old_path


# vmunet's dataset.py + models/vmunet/vmunet.py (which itself does
# `from models.vmunet.vmamba import VSSM`, so vmunet/ must be on sys.path
# while it's imported).
vmunet_dataset = load_module_from_path(
    "_vmunet_dataset", os.path.join(VMUNET_DIR, "dataset.py"))
vmunet_model_mod = load_module_from_path(
    "_vmunet_vmunet", os.path.join(VMUNET_DIR, "models", "vmunet", "vmunet.py"),
    extra_sys_path=VMUNET_DIR)
RealDataset = vmunet_dataset.RealDataset
VMUNet = vmunet_model_mod.VMUNet


def load_samus(sam_ckpt, samus_checkpoint, encoder_input_size, device):
    # Loading vmunet's model above registered a top-level `models` package
    # (and its submodules) in sys.modules pointing at vmunet/models/. Drop
    # those cached entries so SAMUS's own `models.segment_anything_samus...`
    # resolves against samus/models/ instead of reusing the stale cache.
    for name in list(sys.modules):
        if name == "models" or name.startswith("models."):
            del sys.modules[name]

    sys.path.insert(0, SAMUS_DIR)
    from models.segment_anything_samus.build_sam_us import samus_model_registry

    class ModelArgs:
        pass
    ModelArgs.encoder_input_size = encoder_input_size
    model = samus_model_registry["vit_b"](args=ModelArgs(), checkpoint=sam_ckpt)
    state_dict = torch.load(samus_checkpoint, map_location="cpu")
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def dice_score(pred_binary, gt_binary):
    intersect = (pred_binary * gt_binary).sum()
    denom = pred_binary.sum() + gt_binary.sum()
    if denom == 0:
        return None
    return float(2 * intersect / denom)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vmunet_checkpoint", required=True)
    parser.add_argument("--samus_checkpoint", required=True)
    parser.add_argument("--sam_ckpt", required=True,
                         help="Official SAM vit_b checkpoint (used only for architecture construction)")
    parser.add_argument("--bad_dir", required=True)
    parser.add_argument("--bad_seg_dir", required=True)
    parser.add_argument("--bad_key_seg_dir", required=True)
    parser.add_argument("--bad_mask_dir", required=True)
    parser.add_argument("--bad_roi_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--vmunet_img_size", type=int, default=256)
    parser.add_argument("--samus_img_size", type=int, default=256)
    parser.add_argument("--vmunet_input_channels", type=int, default=3)
    parser.add_argument("--vmunet_num_classes", type=int, default=2)
    parser.add_argument("--vmunet_threshold", type=float, default=0.3,
                         help="Threshold for the VM-Unet-only baseline segmentation")
    parser.add_argument("--gpu_id", default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda")

    print("Loading VM-Unet:", args.vmunet_checkpoint)
    vmunet = VMUNet(input_channels=args.vmunet_input_channels, num_classes=args.vmunet_num_classes)
    vm_state = torch.load(args.vmunet_checkpoint, map_location="cpu")
    if "model_state_dict" in vm_state:
        vm_state = vm_state["model_state_dict"]
    vm_state = {k: v for k, v in vm_state.items()
                if not (k.endswith("total_ops") or k.endswith("total_params"))}
    vmunet.load_state_dict(vm_state)
    vmunet = vmunet.to(device).eval()

    print("Loading SAMUS:", args.samus_checkpoint)
    samus = load_samus(args.sam_ckpt, args.samus_checkpoint, args.samus_img_size, device)

    tf = transforms.Compose([transforms.ToTensor()])
    bad_dataset = RealDataset(args.bad_dir, args.bad_seg_dir, args.bad_key_seg_dir,
                               args.bad_mask_dir, roi_dir=args.bad_roi_dir,
                               img_size=args.vmunet_img_size, transform=tf)
    loader = DataLoader(bad_dataset, batch_size=1, shuffle=False, num_workers=4)
    print(f"Evaluating {len(bad_dataset)} GMH-IVH slices...")

    example_dir = os.path.join(args.out_dir, "example_predictions")
    os.makedirs(example_dir, exist_ok=True)
    n_examples_saved = 0

    vmunet_dices, combo_dices = [], []

    with torch.no_grad():
        for img, seg, key_seg, mask, roi, img_path in loader:
            gt = (roi.squeeze().numpy() > 0).astype(np.uint8)

            # --- Stage 2a: VM-Unet heatmap ---
            img_vm = img.to(device).repeat_interleave(3, dim=1)
            out = vmunet(img_vm)
            heatmap = out[:, 1:2, :, :].squeeze().cpu().numpy()

            vm_pred_binary = (heatmap >= args.vmunet_threshold).astype(np.uint8)
            d_vm = dice_score(vm_pred_binary, gt)
            if d_vm is not None:
                vmunet_dices.append(d_vm)

            # --- point prompt: heatmap argmax, (row, col) -> (x, y) ---
            row, col = np.unravel_index(np.argmax(heatmap), heatmap.shape)
            point_xy = np.array([[col, row]], dtype=np.float32)  # (1, 2), (x, y)

            # --- Stage 2b: SAMUS refined segmentation using that point ---
            img_samus = img.squeeze(0).repeat(3, 1, 1).unsqueeze(0).to(device).float()
            coords = torch.as_tensor(point_xy, dtype=torch.float32, device=device)[None, :, :]
            labels = torch.as_tensor([[1]], dtype=torch.int, device=device)
            pred = samus(img_samus, (coords, labels))

            prob = torch.sigmoid(pred["masks"]).squeeze().cpu().numpy()
            combo_pred_binary = (prob >= 0.5).astype(np.uint8)
            d_combo = dice_score(combo_pred_binary, gt)
            if d_combo is not None:
                combo_dices.append(d_combo)

            if n_examples_saved < 8:
                name = os.path.basename(img_path[0])
                Image.fromarray((heatmap * 255).clip(0, 255).astype(np.uint8)).save(
                    os.path.join(example_dir, f"{name}_vmunet_heatmap.png"))
                Image.fromarray((combo_pred_binary * 255).astype(np.uint8)).save(
                    os.path.join(example_dir, f"{name}_combo_pred_mask.png"))
                Image.fromarray((gt * 255).astype(np.uint8)).save(
                    os.path.join(example_dir, f"{name}_gt_mask.png"))
                n_examples_saved += 1

    results = {
        "vmunet_checkpoint": args.vmunet_checkpoint,
        "samus_checkpoint": args.samus_checkpoint,
        "n_bad_slices": len(bad_dataset),
        "vmunet_only_dsc_mean": float(np.mean(vmunet_dices)) if vmunet_dices else None,
        "vmunet_only_dsc_n_slices": len(vmunet_dices),
        "vmunet_threshold": args.vmunet_threshold,
        "vmunet_plus_samus_dsc_mean": float(np.mean(combo_dices)) if combo_dices else None,
        "vmunet_plus_samus_dsc_n_slices": len(combo_dices),
    }
    with open(os.path.join(args.out_dir, "test_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    print(f"Saved metrics + {n_examples_saved} example predictions to {args.out_dir}")


if __name__ == "__main__":
    main()
