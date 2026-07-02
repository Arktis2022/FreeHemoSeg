# Pseudo GMH-IVH Anomaly Synthesis

This module implements Stage 1 (Data Synthesis) of the FreeHemoSeg framework:
generating a synthetic GMH-IVH ("pseudo-hemorrhage") 2D brain slice from a
normal fetal brain T2-weighted slice and its tissue segmentation, without
using any real lesion data.

Corresponds to Figure 1B and eAppendix 3-5 of the manuscript.

## Pipeline

1. **Candidate ROI selection** (`roi_selection.py`) — using the tissue
   segmentation, select one of four anatomically plausible hemorrhage
   regions (ventricles+DGM / ventricles only / DGM only / white matter),
   sampled with probability (0.3, 0.3, 0.3, 0.1).
2. **Random shape generation** (`random_shape.py`) — generate a random lesion
   shape confined to the candidate ROI, using uniform noise + Gaussian blur +
   thresholding + morphological cleanup.
3. **Intensity darkening + boundary smoothing** (`synthesize.py`,
   `boundary_smoothing.py`) — darken the lesion region to mimic T2-weighted
   hemorrhage hypointensity and soften the lesion boundary.

## Inputs

Each input is a single-channel (grayscale) PNG of a 2D fetal brain slice at
a consistent resolution (e.g. 512x512):

- `img`: the normal T2-weighted brain slice (0-255 grayscale).
- `seg`: full tissue segmentation, with nnU-Net labels multiplied by 10 (this
  repo's preprocessing convention; label 10 = white matter, 20 = ventricle,
  60 = deep gray matter, etc.).
- `key_seg`: the segmentation restricted to just the ventricle (20) and deep
  gray matter (60) labels, used to build the candidate hemorrhage ROI.

A worked example is provided in `example_data/`.

## Usage

```bash
python run_example.py \
    --img example_data/img_0001_100_cor.png \
    --seg example_data/seg_0001_100_cor.png \
    --key_seg example_data/key_seg_0001_100_cor.png \
    --out_dir example_output \
    --seed 0
```

This writes three files to `example_output/`:

- `<name>_pseudo_hemorrhage.png` — the synthesized pseudo-GMH-IVH slice.
- `<name>_lesion_mask.png` — the binary mask of the synthesized lesion.
- `<name>_candidate_roi.png` — the candidate hemorrhage region used to
  constrain the lesion shape (for inspection/debugging).

## Dependencies

`numpy`, `opencv-python`, `scikit-image`, `Pillow`.
