# SAMUS Fine-Tuning (FreeHemoSeg Stage 2b)

Fine-tunes SAMUS — SAM adapted for medical images via a CNN branch and
cross-branch attention (CBA) — for point-prompted GMH-IVH lesion
segmentation. Corresponds to eAppendix 7 of the manuscript and the "Model
Training" stage of Figure 1C. Takes over from VM-Unet's coarse heatmap: at
inference time, the coordinates of VM-Unet's peak heatmap response become
the point prompt fed into this model.

## Files

- `config.py` — `SamusConfig` dataclass (defaults match eAppendix 7: Adam,
  lr=1e-4, batch size 8, 20 epochs, 0.5% per-epoch subsampling when
  training on synthetic data).
- `prompts.py` — `random_click`/`fixed_click`: sample a point prompt from
  a ground-truth lesion mask.
- `dataset.py` — `LesionSegDataset`: loads an image + binary lesion mask,
  derives a point prompt (and a jittered bounding box, unused by the point
  prompt path but kept for compatibility) per sample.
- `losses.py` — `MaskDiceAndBCELoss`: `0.2 * BCEWithLogitsLoss(pos_weight=2)
  + 0.8 * DiceLoss` on the 128x128 low-resolution logits.
- `models/segment_anything_samus/` — the SAMUS model. `modeling/mask_decoder.py`,
  `prompt_encoder.py`, and `transformer.py` are vendored unmodified from the
  official SAM implementation. `modeling/image_encoder.py` and
  `modeling/samus.py` contain SAMUS's actual contribution: a parallel CNN
  branch (`SingleCNNEmbed`) fused into the ViT branch via cross-branch
  attention (`ParaBlock`/`qkvAttention`) at every transformer block, plus
  lightweight adapters — this is the only part of the encoder that gets
  fine-tuned (see `Samus.__init__`'s parameter-freezing logic).
- `train.py` — training entry point.

## Data layout

`LesionSegDataset` expects, under `--data_path`:
```
img/<name>.png                    # grayscale slice
label/<name>_mask.png             # binary lesion mask
MainPatient/{train,val,test}.txt  # one filename per line per split
```
For the synthetic-data training pass, point this at the same output used
by VM-Unet training (Training Dataset C's fake images + their synthesis
lesion masks, reformatted into this layout).

## Fine-tuning logic (eAppendix 7)

- Preserves SAM's original prompt encoder and mask decoder unchanged and
  frozen.
- Only the image encoder's newly-added components remain trainable: the
  CNN embedding branch, its positional embedding, the lightweight adapters
  injected into each transformer block, and the relative-position
  embeddings of the four global-attention blocks (indices 2, 5, 8, 11 for
  vit_b) — everything else in the encoder (the original SAM ViT weights)
  stays frozen.
- Point prompt: one pixel sampled uniformly at random from the lesion mask
  per training step (`prompts.random_click`); deterministic (mask-center)
  sampling at evaluation time.
- When training on synthetic data, only 0.5% of the dataset is subsampled
  per epoch (mirrors VM-Unet's 1% subsampling, same overfitting concern);
  real-data training uses the full dataset every epoch.

## Usage

```bash
python train.py \
    --data_path /path/to/Training_Dataset_C_reformatted \
    --sam_ckpt checkpoints/sam_vit_b_01ec64.pth
```

Download the official SAM `vit_b` checkpoint (`sam_vit_b_01ec64.pth`) from
https://github.com/facebookresearch/segment-anything before running.

## Dependencies

`torch`, `opencv-python`, `numpy`, `tqdm`.

## Known data-layout gotcha (observed on this project's dataset)

When training against this project's `Fetal_nesvor_fake` dataset, the
shipped `val.txt` split file has filenames with a stray `pa` inserted
(e.g. `img_pa009_101_tra_bad.png`) that don't match the actual files on
disk (`img_009_101_tra_bad.png`) — `test.txt` had already been corrected
for the same issue via a `fix_test_txt.py` script in that dataset
directory, but `val.txt` had not. Rather than editing the original file,
a corrected copy (`val_fixed.txt`, same directory) was generated and used
instead — see `config.py`'s `val_split` field for how to point at it.

## Combined pipeline evaluation

`combo_test.py` evaluates a VM-Unet checkpoint and a SAMUS checkpoint
together, reproducing the Stage 3 inference logic (VM-Unet heatmap peak ->
SAMUS point prompt -> refined mask), and reports both the VM-Unet-only and
combined Dice on the same GMH-IVH test slices:

```bash
python combo_test.py \
    --vmunet_checkpoint /path/to/vmunet.pth \
    --samus_checkpoint /path/to/samus.pth \
    --sam_ckpt checkpoints/sam_vit_b_01ec64.pth \
    --bad_dir .../test/bad/bad --bad_seg_dir ... --bad_key_seg_dir ... --bad_mask_dir ... --bad_roi_dir ... \
    --out_dir output/combo
```

Note: this script imports both `vmunet/` and `samus/` (which each define a
same-named `dataset.py` and a top-level `models` package), so it loads them
via `importlib` from explicit file paths and clears `sys.modules['models']`
between the two imports rather than relying on ordinary package resolution.
