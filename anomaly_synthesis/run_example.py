"""Run the pseudo GMH-IVH synthesis pipeline on one example normal slice.

Usage:
    python run_example.py \\
        --img example_data/img_0001_100_cor.png \\
        --seg example_data/seg_0001_100_cor.png \\
        --key_seg example_data/key_seg_0001_100_cor.png \\
        --out_dir example_output \\
        --scenario 1

If --scenario is omitted, one of the four hemorrhage scenarios is sampled
randomly (see roi_selection.py).
"""

import argparse
import os

import numpy as np
from PIL import Image

from synthesize import synthesize_pseudo_hemorrhage


def load_gray(path):
    return np.array(Image.open(path).convert("L"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--img", required=True, help="Normal T2w brain slice (PNG)")
    parser.add_argument("--seg", required=True, help="Full tissue segmentation (PNG)")
    parser.add_argument("--key_seg", required=True,
                         help="Segmentation restricted to ventricle/DGM labels (PNG)")
    parser.add_argument("--out_dir", required=True, help="Output directory")
    parser.add_argument("--scenario", type=int, default=None, choices=[1, 2, 3, 4],
                         help="Fix the hemorrhage scenario instead of sampling it")
    parser.add_argument("--seed", type=int, default=None,
                         help="Random seed for reproducibility")
    args = parser.parse_args()

    if args.seed is not None:
        np.random.seed(args.seed)
        import random
        random.seed(args.seed)

    img = load_gray(args.img)
    seg = load_gray(args.seg)
    key_seg = load_gray(args.key_seg)

    result = synthesize_pseudo_hemorrhage(img, seg, key_seg, scenario=args.scenario)

    os.makedirs(args.out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.img))[0]

    Image.fromarray(result["image"]).save(
        os.path.join(args.out_dir, f"{base}_pseudo_hemorrhage.png"))
    Image.fromarray(result["lesion_mask"] * 255).save(
        os.path.join(args.out_dir, f"{base}_lesion_mask.png"))
    Image.fromarray(result["roi_mask"]).save(
        os.path.join(args.out_dir, f"{base}_candidate_roi.png"))

    print(f"Scenario used: {result['scenario']}")
    print(f"Lesion area (pixels): {int(result['lesion_mask'].sum())}")
    print(f"Saved outputs to: {args.out_dir}")


if __name__ == "__main__":
    main()
