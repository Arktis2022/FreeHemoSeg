"""Fixed-threshold segmentation evaluation on retained lesion-positive slices.

Input CSV columns: case_id,slice_id,probability,reference.
Each path names one 2D .npy array and is relative to the CSV directory.
Reference masks must contain 0/1 or 0/255. Probabilities must be unquantized
floating-point values on the same grid. No resizing or threshold fitting occurs.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score


def evaluate(records, threshold=0.3, comparison=">", bootstrap=2000, seed=42):
    """Aggregate lesion-positive slices; whole cases are bootstrap units.

    records: iterable of (case_id, slice_id, probability_2d, reference_2d).
    Normal slices are counted and excluded from these segmentation endpoints.
    Diagnosis requires the full clinical cohort and is a separate endpoint.
    """
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be finite and in [0, 1]")
    if comparison not in (">", ">="):
        raise ValueError("comparison must be > or >=")
    if bootstrap < 0:
        raise ValueError("bootstrap must be nonnegative")
    cases = defaultdict(lambda: {"dice": [], "probability": [], "reference": []})
    seen = set()
    excluded = 0
    for case, slice_id, probability, reference in records:
        if not isinstance(case, str) or not case or not isinstance(slice_id, str) or not slice_id:
            raise ValueError("case_id and slice_id must be nonempty strings")
        key = (case, slice_id)
        if key in seen:
            raise ValueError(f"Duplicate case/slice key: {key}")
        seen.add(key)
        p, g = np.asarray(probability), np.asarray(reference)
        if p.ndim != 2 or p.shape != g.shape or p.size == 0:
            raise ValueError(f"Expected matching nonempty 2D arrays for {key}")
        if not np.issubdtype(p.dtype, np.floating):
            raise ValueError("Use floating-point probability arrays, not PNG heatmaps")
        if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError(f"Invalid probabilities for {key}")
        values = set(np.unique(g).tolist())
        if not (values <= {0, 1} or values <= {0, 255}):
            raise ValueError(f"Reference must be binary 0/1 or 0/255 for {key}")
        g = g > 0
        if not g.any():
            excluded += 1
            continue
        pred = p > threshold if comparison == ">" else p >= threshold
        dice = 2 * np.count_nonzero(pred & g) / (np.count_nonzero(pred) + np.count_nonzero(g))
        cases[case]["dice"].append(float(dice))
        cases[case]["probability"].append(p.ravel())
        cases[case]["reference"].append(g.ravel())
    if not cases:
        raise ValueError("No lesion-positive slices to evaluate")
    rows = []
    for case, values in sorted(cases.items()):
        scores = np.concatenate(values["probability"])
        truth = np.concatenate(values["reference"])
        rows.append({"case_id": case, "n_slices": len(values["dice"]),
                     "mean_slice_dice": float(np.mean(values["dice"])),
                     "pixel_ap": float(average_precision_score(truth, scores))})
    counts = np.array([r["n_slices"] for r in rows], dtype=np.int64)
    dice_sums = np.array([sum(cases[r["case_id"]]["dice"]) for r in rows])
    ap = np.array([r["pixel_ap"] for r in rows])
    dice_ci = ap_ci = None
    if bootstrap and len(rows) > 1:
        rng = np.random.default_rng(seed)
        dice_samples, ap_samples = [], []
        for _ in range(bootstrap):
            indices = rng.integers(0, len(rows), size=len(rows))
            dice_samples.append(float(dice_sums[indices].sum() / counts[indices].sum()))
            ap_samples.append(float(ap[indices].mean()))
        dice_ci = np.quantile(dice_samples, [0.025, 0.975]).tolist()
        ap_ci = np.quantile(ap_samples, [0.025, 0.975]).tolist()
    return {
        "endpoint": "fixed_threshold_segmentation_on_lesion_positive_slices",
        "threshold": threshold, "comparison": comparison,
        "threshold_fitted_on_input": False,
        "n_input_slices": len(seen), "n_retained_slices": int(counts.sum()),
        "n_excluded_lesion_negative_slices": excluded, "n_retained_cases": len(rows),
        "slice_macro_dice": float(dice_sums.sum() / counts.sum()),
        "case_macro_pixel_ap": float(ap.mean()),
        "slice_macro_dice_95ci": dice_ci, "case_macro_pixel_ap_95ci": ap_ci,
        "bootstrap_unit": "whole case; retain slice weights for Dice",
        "bootstrap_replicates": bootstrap, "bootstrap_seed": seed,
        "per_case": rows,
    }


def load_manifest(path):
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"case_id", "slice_id", "probability", "reference"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("CSV requires case_id,slice_id,probability,reference columns")
        for row in reader:
            p = np.load(path.parent / row["probability"], allow_pickle=False)
            g = np.load(path.parent / row["reference"], allow_pickle=False)
            yield row["case_id"], row["slice_id"], p, g


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--comparison", choices=[">", ">="], default=">")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = evaluate(load_manifest(args.manifest), args.threshold, args.comparison,
                      args.bootstrap, args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_case"}, indent=2))


if __name__ == "__main__":
    main()
