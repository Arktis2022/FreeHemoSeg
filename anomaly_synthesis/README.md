# Pseudo-hemorrhage synthesis

Generate a synthetic GMH-IVH slice and its lesion mask from a normal fetal
brain T2-weighted MRI slice and tissue segmentations.

## Inputs

Use aligned, single-channel uint8 PNGs, normally 512×512:

- `--img`: normal T2-weighted slice, intensities 0–255.
- `--seg`: full tissue map; label 10 = white matter, 20 = ventricle,
  and 60 = deep gray matter.
- `--key-seg`: tissue map containing only labels 0, 20 and 60.

## Run

Install `numpy`, `opencv-python`, and `Pillow`, then run from the repository root:

```bash
python -m anomaly_synthesis.run_example \
  --img input/image.png \
  --seg input/tissue.png \
  --key-seg input/ventricle_dgm.png \
  --out-dir output --seed 42
```

The existing PNGs in `example_data/` can also be used. Add `--scenario 1`,
`2`, `3`, or `4` to fix the anatomical branch. Otherwise, branch probabilities
are `[0.95/3, 0.95/3, 0.95/3, 0.05]`. The same inputs and seed reproduce the
same output in the same numerical environment.

The command writes three PNGs:

- `*_pseudo_hemorrhage.png`: synthesized image.
- `*_lesion_mask.png`: **0/1** mask for model training.
- `*_lesion_preview.png`: **0/255** mask for viewing.

The generator uses three initial 5×5 ROI dilations, shape blur sigma 15,
an intensity offset of −0.1 after sampling, and a final whole-image
7×7 Gaussian blur with sigma 30. Branches 1/2 exclude a tissue label and then
dilate once more; they are candidate regions, not strict tissue-only masks.
Empty masks are retained if all 15 shape attempts fail.

For Python use, import `synthesize_pseudo_hemorrhage` from `anomaly_synthesis`
and pass `(image, tissue, key_tissue, seed=42)`. Use a different seed for each
normal slice, generate the synthetic pool once, and reuse it during training.
