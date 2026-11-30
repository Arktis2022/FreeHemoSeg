# FreeHemoSeg

Code for **Annotation-free deep learning for detection and segmentation of fetal germinal matrix-intraventricular hemorrhage in brain MRI**.

FreeHemoSeg synthesizes pseudo-hemorrhage from normal fetal brain MRI and anatomical masks, then trains VM-Unet for localization and SAMUS for segmentation without real lesion annotations.

This repository contains two modules:

- [`anomaly_synthesis/`](anomaly_synthesis/): pseudo-hemorrhage generation.
- [`model_training/`](model_training/): VM-Unet and SAMUS training.

## Installation

Synthesis only requires NumPy, OpenCV and Pillow:

```bash
pip install numpy==1.24.4 opencv-python==4.9.0.80 Pillow==10.2.0
```

For model training, use Python 3.10 with Linux and CUDA 11.7:

```bash
pip install torch==1.13.0+cu117 torchvision==0.14.0+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
pip install --no-build-isolation -r requirements.txt
```

## Anomaly synthesis

```bash
python -m anomaly_synthesis.run_example \
  --img anomaly_synthesis/example_data/img_0001_100_cor.png \
  --seg anomaly_synthesis/example_data/seg_0001_100_cor.png \
  --key-seg anomaly_synthesis/example_data/key_seg_0001_100_cor.png \
  --out-dir example_output --seed 42
```

See the [synthesis instructions](anomaly_synthesis/README.md) for input labels and outputs.

## Model training

Prepare paired synthetic images, lesion masks and normal images as described in the [training instructions](model_training/README.md), then run:

```bash
python -m model_training.train --manifest data/train.json --stage vm \
  --pretrained pretrained_weights/vmamba_small_e238_ema.pth --output-dir runs/vmunet

python -m model_training.train --manifest data/train.json --stage sam \
  --pretrained pretrained_weights/sam_vit_b_01ec64.pth --output-dir runs/samus
```

Trained weights: [VM-Unet](https://github.com/Arktis2022/FreeHemoSeg/releases/download/models/freehemoseg_vmunet.pth) · [SAMUS](https://github.com/Arktis2022/FreeHemoSeg/releases/download/models/freehemoseg_samus.pth).

## Citation

[Paper](https://arxiv.org/abs/2605.09575)

```bibtex
@article{liu2026freehemoseg,
  title={Annotation-free deep learning for detection and segmentation of fetal germinal matrix-intraventricular hemorrhage in brain MRI},
  author={Liu, Mingxuan and Hao, Yingqi and Liao, Yi and others},
  journal={arXiv preprint arXiv:2605.09575},
  year={2026}
}
```

The models build on [VM-Unet](https://github.com/JCruan519/VM-UNet), [VMamba](https://github.com/MzeroMiko/VMamba), [SAMUS](https://github.com/xianlin7/SAMUS) and [Segment Anything](https://github.com/facebookresearch/segment-anything).

Raw fetal MRI data are not publicly distributed due to patient privacy. Please contact the corresponding author for licensing terms; upstream components retain their respective licenses.
