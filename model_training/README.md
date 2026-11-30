# Model training

Train VM-UNet and SAMUS separately using the same pool of synthetic hemorrhage
images from [`anomaly_synthesis`](../anomaly_synthesis). Install the model
dependencies listed in the repository root before training.

## Data

Create a JSON manifest with one record per normal source slice. Paths are
relative to the manifest file, or absolute. Images must be 512 × 512 grayscale
PNGs; lesion masks must store **0 and 1**, not 0 and 255.

```json
{
  "records": [
    {
      "normal_image": "normal/slice001.png",
      "synthetic_image": "synthetic/slice001.png",
      "lesion_mask": "masks/slice001.png"
    }
  ]
}
```

Use a fixed synthetic pool throughout training. The sampler draws 326 source
slices per VM-UNet epoch and 165 per SAMUS epoch, so the manifest must contain
at least those respective counts. Record order determines seeded sampling.

## Commands

Run these commands from the repository root. Supply VMamba-small pretrained
weights for VM-UNet and the SAM ViT-B checkpoint for SAMUS.

```bash
python -m model_training.train --stage vm --manifest data/train.json \
  --pretrained checkpoints/vmamba_small.pth --output-dir runs/vm

python -m model_training.train --stage sam --manifest data/train.json \
  --pretrained checkpoints/sam_vit_b.pth --output-dir runs/sam
```

The default device is `cuda:0`; use `--device` and `--workers` as needed.
Add `--resume` to the same command to continue from the last completed epoch.
Each run saves its last checkpoint (`vm_last.pt` or `sam_last.pt`) and an
append-only `train.jsonl` log. Keep the manifest and input files unchanged
when resuming.

## Training settings

| Setting | VM-UNet | SAMUS |
| --- | --- | --- |
| Epochs / samples per epoch | 10 / 326 | 20 / 165 |
| Batch size | 8, retain last batch | 8, retain last batch |
| Optimizer | AdamW, lr 0.001, weight decay 0.01 | Adam, lr 0.0005 |
| Loss | Focal loss | 0.8 Dice + 0.2 weighted BCE |
| Optimizer updates | 820 | 420 |

VM-UNet performs separate synthetic-image and paired-normal updates per batch.
It uses bicubic resizing to 256 × 256 and a cosine learning-rate schedule.
SAMUS uses joint image/mask augmentation, transformed-mask point prompts, and
128 × 128 supervision. Its prompt encoder, mask decoder, and original SAM
backbone weights are frozen; the adaptation modules are trained. See
`data.py` for resizing and augmentation and `train.py` for the training loop.
