# Saved-probability evaluation

Run from the repository root after installing `requirements-core.txt`:

```bash
python -m evaluation.evaluate --manifest evaluation.csv --output metrics.json
```

The CSV uses your own case and slice identifiers. Paths are relative to the CSV:

```csv
case_id,slice_id,probability,reference
example_a,slice_001,predictions/slice_001.npy,references/slice_001.npy
example_a,slice_002,predictions/slice_002.npy,references/slice_002.npy
example_b,slice_003,predictions/slice_003.npy,references/slice_003.npy
```

Each `.npy` file contains one 2D array on the same grid. Keep the original
floating-point probabilities; PNG heatmaps lose information. References must
be binary (0/1 or 0/255). No resizing or registration is performed here.

The default mask uses **probability > 0.3**. Dice is averaged equally over
retained lesion-positive slices. Pixel AP is computed across all retained
pixels within each case, then averaged equally across cases. Lesion-negative
slices are excluded and counted explicitly. The 95% percentile intervals
resample whole cases (2,000 draws by default), preserving slice weighting for
Dice. With only one retained case, intervals are omitted.

This command evaluates a supplied threshold; it does not optimize a threshold.
The manuscript's *best achievable Dice* instead uses one retrospective shared
threshold per model and cohort, with `>=` comparison. Those results must not
be labeled fixed-threshold performance or treated as deployment thresholds.
Use `--threshold VALUE --comparison '>='` to evaluate a separately specified
threshold and record its selection procedure alongside the output.

Diagnosis needs the full clinical case/slice cohort, including normal cases;
these positive-slice segmentation metrics do not establish diagnostic
specificity. Private study masks, case lists and clinical probability caches
are not included in this repository.
