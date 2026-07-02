# FreeHemoSeg

**Annotation-free deep learning for detection and segmentation of fetal germinal matrix-intraventricular hemorrhage (GMH-IVH) in brain MRI.**

FreeHemoSeg is a deep learning framework that detects and segments fetal
GMH-IVH on T2-weighted brain MRI **without training on any real,
expert-annotated lesion data**. Instead, it synthesizes realistic pseudo
GMH-IVH slices from normal fetal brain images using medical-prior-guided
random shape generation, then trains a coarse localization model (VM-Unet)
and a refined segmentation model (SAMUS, an adapted Segment Anything Model)
entirely on this synthetic data.

This repository contains the code for the two stages of the framework that
require no real lesion data: pseudo-anomaly **data synthesis** and **model
training**, along with checkpoints trained end to end on this synthetic
data.

## Paper

If you use this code, please cite:

> Liu M, Hao Y, Liao Y, et al. Annotation-free deep learning for detection
> and segmentation of fetal germinal matrix-intraventricular hemorrhage in
> brain MRI. *arXiv e-prints*. 2026. arXiv:2605.09575.
> https://arxiv.org/abs/2605.09575

```bibtex
@ARTICLE{2026arXiv260509575L,
       author = {{Liu}, Mingxuan and {Hao}, Yingqi and {Liao}, Yi and {Zhu}, Juncheng and {Li}, Haoxiang and {Yang}, Hongjia and {Chen}, Yifei and {Li}, Yijin and {Anmahapong}, Kasidit and {Li}, Zihan and {Zheng}, Jialan and {Kang}, Min and {Song}, Yan and {Lai}, Hua and {Zhou}, Xiaoling and {Sun}, Nan and {Hu}, Rong and {Ning}, Gang and {Qu}, Haibo and {Tian}, Qiyuan},
        title = "{Annotation-free deep learning for detection and segmentation of fetal germinal matrix-intraventricular hemorrhage in brain MRI}",
      journal = {arXiv e-prints},
     keywords = {Image and Video Processing, Computer Vision and Pattern Recognition},
         year = 2026,
        month = may,
          eid = {arXiv:2605.09575},
        pages = {arXiv:2605.09575},
          doi = {10.48550/arXiv.2605.09575},
archivePrefix = {arXiv},
       eprint = {2605.09575},
 primaryClass = {eess.IV},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2026arXiv260509575L},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```

## Method overview

| Stage | Directory | What it does |
|---|---|---|
| 1. Data synthesis | [`anomaly_synthesis/`](anomaly_synthesis/) | Synthesizes pseudo GMH-IVH slices from normal fetal brain images + tissue segmentation, using medical-prior-guided random shape generation. No real lesion data is used. |
| 2a. Coarse localization | [`model_training/vmunet/`](model_training/vmunet/) | Trains VM-Unet (a VMamba-based U-Net) on the synthesized data to produce a hemorrhage-probability heatmap, used for case-/slice-level diagnosis. |
| 2b. Refined segmentation | [`model_training/samus/`](model_training/samus/) | Fine-tunes SAMUS (SAM adapted for medical images via a CNN branch + cross-branch attention) with point prompts sampled from the same synthesized lesion masks. |
| 3. Inference | *(combine the two above)* | VM-Unet's heatmap drives diagnosis; the coordinates of its peak per-slice response become the point prompt fed into fine-tuned SAMUS for final lesion segmentation. `model_training/samus/combo_test.py` implements and evaluates this combination. |

## Repository layout

```
.
├── anomaly_synthesis/       # Stage 1: pseudo GMH-IVH slice synthesis
│   ├── roi_selection.py
│   ├── random_shape.py
│   ├── boundary_smoothing.py
│   ├── synthesize.py
│   ├── run_example.py       # CLI entry point, run this to try it
│   ├── example_data/        # one real normal slice + its tissue segmentation
│   └── README.md
├── model_training/
│   ├── vmunet/               # Stage 2a: coarse localization model
│   │   ├── train.py
│   │   ├── test.py
│   │   ├── models/vmunet/    # VM-Unet (VSSM/VMamba backbone, vendored)
│   │   └── README.md
│   ├── samus/                 # Stage 2b: refined segmentation model
│   │   ├── train.py
│   │   ├── test.py
│   │   ├── combo_test.py     # Stage 3: evaluate VM-Unet + SAMUS together
│   │   ├── models/segment_anything_samus/  # SAMUS (SAM + CBA, vendored)
│   │   └── README.md
│   └── README.md
└── checkpoints/
    ├── vmunet_best.pth       # VM-Unet, trained on synthetic data (this repo)
    └── samus_best.pth        # SAMUS, fine-tuned on synthetic data (this repo)
```

## Quick start

### 1. Try the data synthesis on the bundled example

```bash
cd anomaly_synthesis
pip install numpy opencv-python scikit-image Pillow
python run_example.py \
    --img example_data/img_0001_100_cor.png \
    --seg example_data/seg_0001_100_cor.png \
    --key_seg example_data/key_seg_0001_100_cor.png \
    --out_dir example_output --seed 0
```

### 2. Run inference with the provided checkpoints

Given a normal-appearing or GMH-IVH-suspicious T2-weighted slice, tissue
segmentation, and ventricle/DGM segmentation (see
`model_training/vmunet/README.md` for the expected input format), load
`checkpoints/vmunet_best.pth` (download link: https://cloud.tsinghua.edu.cn/f/9fa3edf27f19425f9ac4/) with `VMUNet` (see `model_training/vmunet/models/vmunet/vmunet.py`)
to get a hemorrhage heatmap, then feed its peak coordinates as a point
prompt to `checkpoints/samus_best.pth` (see `model_training/samus/models/segment_anything_samus/build_sam_us.py`, download link: https://cloud.tsinghua.edu.cn/f/1b997941f3f24c64a7b9/)
for refined segmentation. `model_training/samus/combo_test.py` is a
complete, runnable reference implementation of this two-stage inference —
point it at your own data directories to reproduce it, or read it as a
template for integrating the two models into your own pipeline.


### 3. Retrain from scratch on your own data

1. Run the data synthesis pipeline (Stage 1) over your pool of normal
   slices + tissue segmentations to build a synthetic training set.
2. Train VM-Unet: `model_training/vmunet/train.py` (needs the
   [VMamba-small pretrained checkpoint](https://github.com/MzeroMiko/VMamba),
   `vmamba_small_e238_ema.pth`, not included here — download it from the
   official VMamba repository).
3. Train SAMUS: `model_training/samus/train.py` (needs the official
   [SAM `vit_b` checkpoint](https://github.com/facebookresearch/segment-anything),
   `sam_vit_b_01ec64.pth`, not included here).

Each module's own README documents its exact data layout, hyperparameters,
and dependencies.

## Checkpoints

`checkpoints/vmunet_best.pth` and `checkpoints/samus_best.pth` were both
trained from scratch on this repository's own synthetic data pipeline
(Stage 1 output), using the exact code in `model_training/`, and evaluated
on a held-out set of real, radiologist-annotated GMH-IVH and normal slices:

| Model | Training | Test result |
|---|---|---|
| VM-Unet | 10 epochs, ~41k synthesized slices, 1% per-epoch subsampling | Slice-level AUROC 0.854, sensitivity 0.678, specificity 0.860 (threshold 0.3); coarse-heatmap lesion DSC 0.226 |
| SAMUS | 20 epochs, same synthesized data reformatted for point-prompted training, fine-tuned from official SAM `vit_b` | Lesion segmentation DSC 0.582 |
| VM-Unet + SAMUS combined (Stage 3) | — | Combined lesion segmentation DSC 0.383 (up from VM-Unet alone) |

These numbers are from a single training run on this project's internal
dataset and are provided as a working reference, not as a reproduction of
the manuscript's reported (larger-scale, multi-hospital) validation
results — see the paper for the validated performance figures.

## Dependencies

- `anomaly_synthesis/`: `numpy`, `opencv-python`, `scikit-image`, `Pillow`.
- `model_training/vmunet/`: `torch`, `mamba_ssm` + `causal_conv1d` (must be
  built against a matching CUDA/torch version), `einops`, `timm`.
- `model_training/samus/`: `torch`, `opencv-python`, `numpy`, `tqdm`.

## Data availability

Raw fetal brain MRI data cannot be readily shared due to patient privacy constraints.

## License

See the manuscript and corresponding author for licensing terms.
