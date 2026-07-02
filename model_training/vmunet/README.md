# VM-Unet Training (FreeHemoSeg Stage 2a)

Trains VM-Unet — a VMamba-based U-Net — to coarsely localize GMH-IVH from a
single T2-weighted brain slice, using only synthesized pseudo-hemorrhage
data (no real lesion annotations). Corresponds to eAppendix 6 of the
manuscript and the "Model Training" stage of Figure 1C.

## Files

- `config.py` — `VMUnetConfig` dataclass with all data paths and
  hyperparameters (defaults match eAppendix 6: AdamW, lr=0.001, batch
  size 8, 10 epochs, 1% per-epoch subsampling).
- `dataset.py` — `FakeTrainDataset` (synthetic + paired normal slices) and
  `RealDataset` (real slices with a single ROI mask, for the true-data
  ablation and for good/bad test-set evaluation).
- `losses.py` — `FocalLoss`.
- `models/vmunet/vmunet.py` — `VMUNet`, a thin wrapper around the VSSM
  backbone that handles 1->3 channel repetition, output softmax, and
  loading the VMamba pretrained checkpoint into both encoder and decoder.
- `models/vmunet/vmamba.py` — the VSSM/VMamba backbone (encoder-decoder
  with Visual State Space blocks), vendored unmodified from the official
  VM-UNet / VMamba implementation.
- `train.py` — training entry point.

## Data layout

Point the `fake_*` config fields at the output of the anomaly synthesis
stage (Training Dataset C): parallel directories of same-named PNGs —
`fake_img/`, `fake_seg/`, `fake_mask/`, `fake_key_seg/`, `fake_label/`
(the synthesized lesion mask), `fake_limit/` (the candidate hemorrhage ROI
used during synthesis). `good_dir` should point at the pool of untouched
normal slices (Training Dataset B), index-aligned with the fake set.

## Training logic (eAppendix 6)

Each epoch:
1. Randomly subsample 1% of Training Dataset C (`per_epoch_sample_fraction`)
   — full-dataset training overfits to synthesis artifacts.
2. For each batch, run **two independent** forward/backward/optimizer-step
   passes: one on the synthesized slice against its lesion mask, one on the
   paired normal slice against an all-zero mask. This is not a single
   combined loss — the two updates are sequential with separate
   `zero_grad()` calls, matching the original implementation.
3. Grayscale input is repeated to 3 channels before the forward pass, since
   the VMamba encoder is initialized from an RGB-pretrained checkpoint
   (`vmamba_small_e238_ema.pth`).

## Usage

Download `vmamba_small_e238_ema.pth` (VMamba-small pretrained weights) and
point `VMUnetConfig.pretrained_ckpt` at it, set the `fake_*`/`good_dir`
paths, then:

```bash
python train.py
```

Checkpoints are written to `<work_dir>/checkpoints/latest.pth` after every
epoch.

## Dependencies

`torch`, `mamba_ssm`, `causal_conv1d` (both required by the VMamba
backbone's selective-scan op — must be built against a matching CUDA/torch
version), `einops`, `timm`, `numpy`, `Pillow`.
