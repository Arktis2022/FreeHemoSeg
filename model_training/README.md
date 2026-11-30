# R1 model training and inference

The R1 entry point is `python -m model_training.train_r1`. It implements the
fixed G02 training recipe used for the revised experiments. The numerical
settings are in the revised supplement eAppendices 1–2.

| Stage | Seed | Epochs | Sources per epoch | Batch | Optimizer updates |
|---|---:|---:|---:|---:|---:|
| VM-UNet | 42 | 10 | 326 | 8, keep last batch | 820 |
| SAMUS | 1442 | 20 | 165 | 8, keep last batch | 420 |

VM performs **two separate optimizer steps per batch**: synthesized image with
its lesion mask, then the paired original normal image with an all-zero target.
It uses focal loss, AdamW (lr 0.001, betas 0.9/0.999, eps 1e-8, weight decay
0.01), and an epoch-stepped cosine schedule (Tmax 50, minimum lr 1e-5). SAMUS
uses Adam (lr 0.0005, betas 0.9/0.999, eps 1e-8, weight decay 0), with
`0.2 × BCEWithLogits(pos_weight=2) + 0.8 × squared-denominator Dice` on its
128×128 logits. Its prompt encoder and mask decoder are frozen; the image
encoder adaptation parameters follow `Samus.__init__`.

## Prepare a fixed synthetic pool

Use the G02 recipe in [`anomaly_synthesis`](../anomaly_synthesis/README.md).
The R1 run used a **fixed, materialized PNG pool**, not a freshly generated
lesion each epoch. The original ordered catalogue contained 40,863 normal
slices from 347 volumes; the union of the two final training schedules consumed
6,065 source slices. A source retained the same synthetic image/mask whenever
sampled again. SAM augmentation is applied after loading this fixed image.

Create an ordered JSON manifest with explicit pairing. Paths are resolved
relative to the manifest, and `lesion_mask` must be a native grayscale uint8
**0/1** PNG (not the 0/255 visualization mask). All three images use a 512×512
grid. The source normal image must be unmodified.

```json
{
  "records": [
    {
      "synthetic_image": "synthetic/slice_0001.png",
      "lesion_mask": "labels/slice_0001.png",
      "normal_image": "normal/slice_0001.png"
    }
  ]
}
```

The example shows one record; full training needs at least 326 distinct sources
for VM and 165 for SAM. Optional `<field>_sha256` entries are verified. All
scheduled inputs are fingerprinted before training and checked on every load.
Unscheduled synthetic paths may be placeholders in a full logical catalogue;
only entries selected by the frozen plan must have materialized images.
Manifest order determines the sampling universe; file names are never paired
by independent directory sorting.

## Train

Run from the repository root after installing the model dependencies. Supply
trusted official VMamba-small and SAM `vit_b` initialization checkpoints.

```bash
python -m model_training.train_r1 \
  --manifest data/train.json --stage vm \
  --pretrained weights/vmamba_small_e238_ema.pth \
  --output-dir runs/r1_vm --device cuda:0

python -m model_training.train_r1 \
  --manifest data/train.json --stage sam \
  --pretrained weights/sam_vit_b_01ec64.pth \
  --output-dir runs/r1_sam --device cuda:0
```

Each run records its exact sampling plan, per-input hashes, initialization
hash, losses, update count, and final checkpoint. Membership is sampled without
replacement per epoch using Python RNG; Torch supplies a separately seeded
permutation. Each SAM example has a deterministic transform seed. A custom
`--sampling-plan` accepts a previously saved stage-specific plan. Use
`--prepare-only` to check data and the first transform without constructing the
network, or `--smoke` for a clearly marked one-batch check (2 VM updates or 1 SAM
update). Use a separate output directory for smoke runs. `--resume` resumes an
identical run from its last completed epoch and rejects changed inputs/plans.
The final checkpoint is selected by the fixed budget; no clinical validation
labels are used for model selection.

## Data transforms

- VM: separately resize synthetic and normal grayscale PNGs with PIL bicubic;
  `/255`, then repeat to three channels. Resize the native uint8 0/1 lesion
  mask with PIL bicubic and apply `>0`. This historical mask operation is
  intentional and differs from resizing a 0/255 mask.
- SAM: gamma (p=0.5, gamma=randint(10,25)/10), rotation (p=0.5, ±30 degrees,
  nearest for image and mask), scale/crop (p=0.5, scale 1–1.3), contrast
  (p=0.5, 0.8–2.0), final bilinear image resize to 256 and nearest masks to
  256/128. Flip, Gaussian noise, distortion and affine augmentation are off.
  Point prompts are sampled **after** these transforms, inside a nonempty
  lesion; an empty transformed mask supplies a negative background point.
  Grayscale image tensors are divided by 255; SAMUS does not call its SAM
  RGB mean/std `preprocess` method on this path.

## Inference

```bash
python -m model_training.samus.combo_test \
  --image-dir data/retained_slices \
  --vmunet-checkpoint runs/r1_vm/vm_last.pt \
  --samus-checkpoint runs/r1_sam/sam_last.pt \
  --output-dir outputs/r1 --device cuda:0
```

No tissue masks or lesion references are needed. VM uses one forward pass on
bicubic-resized slices; its global foreground maximum gives an `(x,y)` prompt.
SAM receives a separately bilinear-resized image. It averages the original
sigmoid probability with the horizontally unflipped sigmoid probability from
a mirrored image and mirrored point (`x' = W − 1 − x`). This is a **probability
mean**, not logit averaging. The fixed automatic mask uses `probability > 0.3`.

Outputs include unquantized float32 `.npy` VM/SAM maps, PNG masks, prompt
coordinates and slice scores in `predictions.json`. Optional `--mask-dir`
accepts same-named reference PNGs solely for fixed-threshold Dice scoring;
references are resized with nearest-neighbor interpolation. Optional
`--manifest cases.json` maps each input filename to a case identifier:

```json
{"records": [{"image": "slice_0001.png", "case_id": "example_case"}]}
```

Case scores are maxima over the supplied retained slices. Input slice selection
and fetal reconstruction/parcellation happen upstream. This utility does not
infer all voxels in an unselected whole-volume image or optimize a threshold
against evaluation labels. The manuscript's cohort-optimized best-Dice tables
are a separate evaluation endpoint, not the fixed `>0.3` mask performance.

## Reproducibility scope

This code exposes the numerical recipe and records new runs. Exact replication
of the study weights also requires the original ordered private source pool,
materialized synthesis stream seeds, sampling plan, initialization files and
runtime. The original run used PyTorch 1.13.0+cu117, NumPy 1.24.4 and an A800;
current dependency versions and different hardware may change numerical
results. CPU tests validate data transforms, scheduling and inference logic;
VM's selective-scan implementation requires its CUDA extension for full model
execution. No new full-cohort training result is claimed by this release.

The earlier `vmunet/train.py` and `samus/train.py` are retained as **legacy
examples**; their percentage sampling, validation checkpoint selection and
simplified transforms do not implement the R1 fixed-budget recipe. Use
`train_r1.py` for R1 work.
