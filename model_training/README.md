# Model Training (FreeHemoSeg Stage 2)

Trains the two models used by FreeHemoSeg's detection/segmentation pipeline
(Figure 1C), both on the pseudo GMH-IVH data produced by the
`anomaly_synthesis/` module — no real lesion annotations are used to train
either model.

| Stage | Module | Role | Details |
|---|---|---|---|
| 2a | [`vmunet/`](vmunet/) | Coarse localization: produces a per-pixel hemorrhage-probability heatmap used for case-/slice-level diagnosis (peak heatmap value vs. a threshold) | eAppendix 6 |
| 2b | [`samus/`](samus/) | Refined segmentation: SAM adapted for medical images (CNN branch + cross-branch attention), fine-tuned with point prompts | eAppendix 7 |

## How the two stages connect

At inference time (Stage 3, not part of this directory), VM-Unet's output
heatmap is thresholded for diagnosis, and the coordinates of its
per-slice peak value are used as the point prompt fed into the fine-tuned
SAMUS model, which produces the final refined lesion segmentation. During
*training*, the two models are trained independently of each other, both
against the same synthesized data:

- VM-Unet is trained directly against the synthesis lesion mask.
- SAMUS is trained with a point prompt sampled from that same lesion mask,
  supervised by the same mask (downsampled to 128x128).

## Data dependency

Both modules consume the output of `anomaly_synthesis/`: synthesized
pseudo-hemorrhage slices (Training Dataset C) plus their lesion masks. See
each submodule's README for the exact directory layout it expects — the
two layouts differ (VM-Unet's dataset class reads several parallel
directories of same-named PNGs; SAMUS's reads an `img/`/`label/` pair plus
a `MainPatient/*.txt` split file) since the code originates from two
separate research codebases.

## Verified

Both `vmunet/train.py` and `samus/train.py` have been smoke-tested end to
end on this project's actual training data (forward pass, loss
computation, backward pass, optimizer step, and — for VM-Unet — pretrained
checkpoint loading), confirming the cleaned-up code is executable and
numerically sane, not just structurally similar to the original.
