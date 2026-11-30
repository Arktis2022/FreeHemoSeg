"""Generate a pseudo-hemorrhage slice and training mask from aligned PNGs."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from .synthesize import synthesize_pseudo_hemorrhage
else:
    from synthesize import synthesize_pseudo_hemorrhage


def load_gray(path):
    with Image.open(path) as image:
        return np.array(image.convert("L"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--img", required=True, help="Normal T2-weighted slice (PNG)")
    parser.add_argument("--seg", required=True, help="Full tissue segmentation (PNG)")
    parser.add_argument("--key-seg", required=True, help="Ventricle/DGM segmentation (PNG)")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--seed", type=int, help="Random seed for reproducible synthesis")
    parser.add_argument("--scenario", type=int, choices=[1, 2, 3, 4],
                        help="Force one anatomical sampling branch")
    args = parser.parse_args()
    result = synthesize_pseudo_hemorrhage(
        load_gray(args.img), load_gray(args.seg), load_gray(args.key_seg),
        scenario=args.scenario, seed=args.seed,
    )
    destination = Path(args.out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    base = Path(args.img).stem
    Image.fromarray(result["image"]).save(destination / f"{base}_pseudo_hemorrhage.png")
    Image.fromarray(result["lesion_mask"]).save(destination / f"{base}_lesion_mask.png")
    Image.fromarray(result["lesion_mask"] * 255).save(destination / f"{base}_lesion_preview.png")
    print(f"Scenario: {result['scenario']}; lesion area: {int(result['lesion_mask'].sum())} pixels")
    print(f"Saved outputs to: {destination}")


if __name__ == "__main__":
    main()
