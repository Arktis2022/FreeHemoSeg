"""Run G02 pseudo-hemorrhage synthesis on one aligned normal T2w slice."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from .synthesize import RECIPES, derive_stream_seeds, synthesize_pseudo_hemorrhage
else:
    from synthesize import RECIPES, derive_stream_seeds, synthesize_pseudo_hemorrhage


def load_gray(path):
    with Image.open(path) as image:
        return np.array(image.convert("L"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--img", required=True, help="Normal T2w brain slice (PNG)")
    parser.add_argument("--seg", required=True, help="Full tissue segmentation (PNG)")
    parser.add_argument("--key_seg", "--key-seg", required=True,
                        help="Ventricle/DGM segmentation (PNG, labels 20/60)")
    parser.add_argument("--out_dir", "--out-dir", required=True, help="Output directory")
    parser.add_argument("--scenario", type=int, choices=[1, 2, 3, 4],
                        help="Force one anatomical sampling branch")
    parser.add_argument("--recipe", choices=tuple(RECIPES), default="g02",
                        help="g02 is the final recipe; historical variants are explicit opt-ins")
    parser.add_argument("--seed", type=int, help="Seed for all random streams")
    parser.add_argument("--source-id", default="", help="Optional stable source key for batch generation")
    parser.add_argument("--source-name", default="", help="Optional stable slice key for batch generation")
    parser.add_argument("--stream-seeds", help="JSON file with branch/shape/intensity seeds for exact replay")
    args = parser.parse_args()
    if args.stream_seeds and (args.seed is not None or args.source_id or args.source_name):
        parser.error("--stream-seeds cannot be combined with --seed or source keys")
    if (args.source_id or args.source_name) and args.seed is None:
        parser.error("Source keys require --seed")
    seeds = None
    if args.stream_seeds:
        seeds = json.loads(Path(args.stream_seeds).read_text())
    elif args.seed is not None:
        seeds = derive_stream_seeds(args.seed, args.source_id, args.source_name)
    result = synthesize_pseudo_hemorrhage(
        load_gray(args.img), load_gray(args.seg), load_gray(args.key_seg),
        scenario=args.scenario, recipe=args.recipe, seeds=seeds,
    )
    destination = Path(args.out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    base = Path(args.img).stem
    Image.fromarray(result["image"]).save(destination / f"{base}_pseudo_hemorrhage.png")
    Image.fromarray(result["lesion_mask"]).save(destination / f"{base}_lesion_mask.png")
    Image.fromarray(result["lesion_mask"] * 255).save(destination / f"{base}_lesion_preview.png")
    Image.fromarray(result["roi_mask"]).save(destination / f"{base}_candidate_roi.png")
    # Metadata records replay seeds without copying source keys or private paths.
    (destination / f"{base}_synthesis.json").write_text(
        json.dumps(result["metadata"], indent=2) + "\n"
    )
    print(f"Recipe: {args.recipe}; scenario: {result['scenario']}")
    print(f"Lesion area (pixels): {int(result['lesion_mask'].sum())}")
    print(f"Saved outputs to: {destination}")


if __name__ == "__main__":
    main()
