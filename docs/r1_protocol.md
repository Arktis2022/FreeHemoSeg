# R1 G02 protocol and checkpoint provenance

This document identifies the final G02 models used for the revised clinical
analyses and the parameters needed to apply their two-stage inference. The
machine-readable reference is [configs/r1_g02.json](../configs/r1_g02.json).
That file records the archived protocol; the training scripts do not load it
automatically.

## Final clinical models and development models

The final clinical pair was trained in run `E05_G02_final_seed42_1442`, using
347 normal fetal volumes as the source pool. The synthesis recipe was selected
on a fixed synthetic development set in the 27-configuration E04 grid. The
final models were trained afresh from their pretrained initializations, with
fixed final optimizer updates; they were not initialized from the fitted grid
candidate. SAM horizontal-flip averaging was selected in synthetic development
and then applied to the locked final pair for clinical evaluation.

Internal and external clinical evaluation records identify the same final
checkpoint pair. Their original training-archive SHA-256 values are:

| Model | Original archive SHA-256 | Final optimizer update |
|---|---|---:|
| VM-UNet | `8c8cd079ad5062156085aa0a35e4736a38c136347461cf1ecab1908572d6612e` | 820 |
| SAMUS | `c1269a22be524eb887c7f094482afa4ee86f29997e8f311528d4d4c495664e27` | 420 |

The development-only pair in run `E04_G02_seed42_1442` has different archive
hashes: VM-UNet
`f46984addcc0708c0100cfc6384e77fc7b2f10aca80e7e620962f5d7ad013019`, and SAMUS
`900acadcecf964bad5c33fe6e67bcaa4a1fc13a28a3ffe4d183d81fa3ff55e93`.
Those files identify the development experiment, not the final clinical model.
The historical reader-study model is also a separate experiment and must not
be inferred to be G02 from a generic filename such as `best.pth`.

Public inference checkpoints are distributed as tensor-only state dictionaries.
Their file hashes differ from the original archives because optimizer state,
training metadata and random-number-generator state are excluded. Consult
[configs/checkpoints.json](../configs/checkpoints.json) for the public asset
names, download URLs, file hashes, archive hashes and tensor counts. Match the
public asset hash when verifying a download; the archive hash documents its
source.

## Previous cloud downloads

The two cloud links in the earlier README were accessible without sign-in on
2026-11-30. Both files were downloaded completely and hashed:

| Previous filename | Bytes | SHA-256 | Relationship to final G02 |
|---|---:|---|---|
| `vmunet_best.pth` | 109789989 | `6402d227dd51ecee3533ee6546677e8791ad7f96981c7bfbd58cbe5e6e85e5a0` | Same 222 parameter keys and shapes, but none of the 222 tensors equal the final G02 values |
| `samus_best.pth` | 533453744 | `5286f65f43fec3254fb36cf118c4546f468a4be13496ada865a03751fc7ee13f` | Legacy tar serialization; its tensor identity was not verified |

Those links do not establish a verified final G02 checkpoint pair. Use the
versioned release assets in `configs/checkpoints.json` for the final R1 model.
A different file hash alone does not prove different tensor values, because
checkpoint packaging can change; the VM comparison above checked tensor
values directly. No parameter claim is made for the unverified legacy SAM
file.

## Selected synthesis recipe

The archived inputs are aligned 512 × 512 grayscale slices and tissue masks.
The first three anatomical branches divide the non-white-matter probability
equally. The resulting branch probabilities are
`[0.31666666666666665, 0.31666666666666665, 0.31666666666666665, 0.05]`.

| Operation | R1 G02 setting |
|---|---|
| Base periventricular dilation | 5 × 5 kernel, 3 iterations |
| Random shape smoothing | Gaussian sigma 15 pixels |
| Shape threshold | Strictly greater than 200 after rescaling to [0, 255] |
| Shape cleanup | Opening, then closing, with a 9 × 9 ellipse |
| Anatomical constraint | Element-wise intersection with the selected candidate region |
| Nonempty-mask attempts | At most 15; retain the empty result if all attempts fail |
| Intensity mixture | Probabilities 0.50 / 0.25 / 0.25 |
| Base intensity intervals | [0.3, 0.4] / [0.4, 0.5] / [0.5, 0.6] |
| Intensity shift | −0.1, applied after sampling each base per-pixel factor |
| Effective intervals | [0.2, 0.3] / [0.3, 0.4] / [0.4, 0.5] |
| Final filtering | 7 × 7 Gaussian, sigma 30, over the whole synthesized slice |
| Output | Clipped to [0, 255] and converted to uint8 |

The synthesis implementation uses separate branch, shape and intensity random
streams. Keep their seeds and stable source keys when reproducing a generated
sample. Merely setting NumPy's global seed does not identify the original
sampling schedule. The 40,863 eligible source slices form the pool; that count
is not the number of optimizer presentations or the number of unique sampled
backgrounds.

## Training record

Both stages use a batch size of 8 and retain incomplete batches. VM inputs
are normalized grayscale images explicitly replicated to three channels. SAM
training receives a normalized single-channel image, which `Samus.forward`
replicates to three channels internally. The VM seed is 42 and the SAM seed
is 1442. The final checkpoint is the fixed final update, without clinical
validation-based early stopping or checkpoint selection.

| Setting | VM-UNet | SAMUS |
|---|---|---|
| Epochs | 10 | 20 |
| Synthetic samples per epoch | 326 | 165 |
| Paired normal samples per epoch | 326 | None |
| Optimizer updates | 820 | 420 |
| Optimizer | AdamW | Adam |
| Learning rate | 0.001 | 0.0005 |
| Weight decay | 0.01 | 0 |
| Loss | Focal loss | 0.2 × weighted BCE + 0.8 × Dice loss |
| Image resize | PIL bicubic to 256 × 256 | PIL bilinear to 256 × 256 |

Each VM paired minibatch has two distinct optimizer updates: first synthetic
images with generated masks, then paired normal images with empty masks.
Its cosine schedule has `T_max=50`, `eta_min=1e-5`, and steps once per epoch.
The run lasts 10 epochs; it does not complete the 50-epoch cosine cycle.
The archived VM target transform resizes a uint8 0/1 mask with bicubic
interpolation and then thresholds at `> 0`; this must be preserved when
replaying that training protocol.

SAMUS uses foreground point prompts sampled after augmentation. If the
augmented mask is empty, the point is a negative prompt with label 0. The
weighted BCE foreground weight is 2; the Dice term uses a squared denominator.
The JSON record provides the image, mask, geometric and intensity augmentation
settings. The prompt encoder and mask decoder are frozen. Training uses the
synthetic lesion masks; the final evaluation reference masks are not training
targets.

A new run with a new source pool or sampling schedule is a new training run,
even when it uses these hyperparameters. Private clinical images and
source-level sampling manifests are not distributed in this repository.

## Clinical inference

1. Convert a retained slice to PIL uint8 grayscale. Independently resize the
   VM input with PIL bicubic and the SAM input with PIL bilinear, each to
   256 × 256. After each resize, convert to float, divide by 255, and replicate
   the grayscale channel to three channels.
2. Run VM-UNet once. Its foreground heatmap maximum is the slice diagnostic
   score. The maximum over the retained slices is the case diagnostic score.
3. Locate the global maximum of the VM foreground heatmap. Use its `(x, y)`
   coordinate as the positive point prompt for SAMUS.
4. Run SAMUS on the original slice and on its horizontal mirror. For the
   mirrored input, transform the prompt with `x' = width - 1 - x`, keeping `y`
   and the point label unchanged.
5. Apply sigmoid to each SAM output, undo the mirrored output's width flip,
   and take the arithmetic mean of the two probability maps.
6. For the archived fixed-threshold segmentation, use `probability > 0.3`.
   This is a segmentation threshold, not a diagnostic case-score threshold.

The revised comparison tables also report a retrospectively optimized
cohort-level **best Dice** upper bound. That statistic selects a threshold
using reference masks and is distinct from fixed-threshold `> 0.3` inference.
Do not interpret a best-Dice result as the accuracy of a prospectively fixed
threshold. Continuous probabilities support both analyses without retraining.

The final clinical protocol records that the new parameter and inference
choices did not use clinical labels for selection. Earlier clinical cohorts
had been viewed before this revision workflow; this record is not a claim
that the whole study was prospectively blinded.

## Software environment

The original training interpreter was located from the archived launch record.
Its installed package versions were read without modification on 2026-11-30.
The archived training record independently records torch and NumPy versions.
This is an environment snapshot, not a complete frozen dependency lock.

| Component | Version |
|---|---|
| Python | 3.8.18 |
| PyTorch | 1.13.0+cu117 |
| torchvision | 0.14.0+cu117 |
| NumPy | 1.24.4 |
| mamba-ssm | 1.0.1 |
| causal-conv1d | 1.0.0 |
| einops | 0.7.0 |
| timm | 0.4.12 |
| opencv-python | 4.9.0.80 |
| Pillow | 10.2.0 |
| SciPy | 1.10.1 |
| scikit-learn | 1.3.2 |
| scikit-image | 0.21.0 |

The VMamba selective-scan and causal-convolution extensions require a
compatible CUDA/PyTorch build. Installing a recent default `mamba-ssm` package
is not a substitute for checking compatibility with the archived backbone.
Use the repository's installation guidance and validate checkpoint loading
before inference.

For a CUDA 11.7 / Python 3.8 environment, install the matching PyTorch build
first and then the recorded project dependencies:

```bash
python -m pip install torch==1.13.0+cu117 torchvision==0.14.0+cu117 \
  --extra-index-url https://download.pytorch.org/whl/cu117
python -m pip install --no-build-isolation -r requirements-r1-cuda.txt
```

See [requirements-r1-cuda.txt](../requirements-r1-cuda.txt) for extension build
requirements. A CUDA toolchain compatible with the installed torch build is
needed for the selective-scan extensions. The historical environment includes
scikit-image; the current synthesis implementation does not require it.
