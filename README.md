# FreeHemoSeg

Annotation-free detection and segmentation of fetal germinal matrix–intraventricular hemorrhage (GMH-IVH) in T2-weighted brain MRI.

FreeHemoSeg synthesizes pseudo-hemorrhage from normal fetal brain images and anatomical tissue masks. A VM-Unet predicts a coarse probability map; its peak provides the point prompt for SAMUS refinement. Model training uses synthetic lesion masks, without expert annotations of real hemorrhage.

## R1 release

This revision implements the selected **G02 synthesis recipe**, the **fixed-budget final training recipe**, and **SAM horizontal-flip probability averaging** used in the revised study. The machine-readable settings are in [`configs/r1_g02.json`](configs/r1_g02.json), with checkpoint provenance and reproduction boundaries in [`docs/r1_protocol.md`](docs/r1_protocol.md).

| Component | R1 setting |
|---|---|
| Anatomical branch probabilities | 0.95/3, 0.95/3, 0.95/3, 0.05 |
| Synthesis | Shape blur sigma 15; intensity offset −0.1; base ROI dilation 3 iterations; final whole-image 7×7 Gaussian blur, sigma 30 |
| VM-Unet training | AdamW, learning rate 0.001; 10 epochs × 326 sources; synthetic and paired normal updates; 820 optimizer updates |
| SAMUS training | Adam, learning rate 0.0005; 20 epochs × 165 sources; 420 optimizer updates |
| Inference | VM single pass; SAM original + horizontally flipped input, mirrored point, probability mean after reversing the flip |
| Default output mask | Probability **> 0.3**; raw float32 probabilities are also saved |

The source pool in the study contained 347 normal cases / 40,863 slices. Exact checkpoint reproduction also requires the original ordered source pool, materialized synthetic images, sampling plan, initialization weights and numerical environment. The public training entry point records these inputs for new runs. See the protocol for which artifacts are public.

## Quick start: synthesis on CPU

Use Python 3.10 or 3.11 for the pinned public dependencies. From the repository root:

```bash
python -m pip install -r requirements-core.txt
python -m anomaly_synthesis.run_example \
  --img anomaly_synthesis/example_data/img_0001_100_cor.png \
  --seg anomaly_synthesis/example_data/seg_0001_100_cor.png \
  --key-seg anomaly_synthesis/example_data/key_seg_0001_100_cor.png \
  --out-dir example_output --recipe g02 --seed 42
```

The command saves a synthetic image, binary lesion mask, candidate ROI and the random-stream seeds required to replay the sample. Inputs must be aligned grayscale images; anatomical labels and explicit historical recipes are documented in [`anomaly_synthesis/README.md`](anomaly_synthesis/README.md).

## Download the R1 weights

```bash
python tools/download_checkpoints.py --output-dir checkpoints
```

The downloader retrieves the tensor-only VM-Unet and SAMUS assets from the [R1 release](https://github.com/Arktis2022/FreeHemoSeg/releases/tag/r1-g02-20261130) and checks their SHA-256 values against [`configs/checkpoints.json`](configs/checkpoints.json). These weights correspond to the final G02 refit, not the synthetic-development checkpoints. The release contains model tensors; private training manifests, optimizer state and random-state archives are excluded.

## Run inference

Model execution requires PyTorch, torchvision and the VMamba CUDA extensions. Install a matching PyTorch/CUDA environment first, then the dependencies described in [`model_training/README.md`](model_training/README.md). [`requirements-r1-cuda.txt`](requirements-r1-cuda.txt) records the key package versions read from the original training environment; it is distinct from the lighter CPU regression-test environment.

```bash
python model_training/samus/combo_test.py \
  --image-dir /path/to/grayscale_slices \
  --vmunet-checkpoint checkpoints/freehemoseg_r1_g02_vmunet.pth \
  --samus-checkpoint checkpoints/freehemoseg_r1_g02_samus.pth \
  --output-dir output/inference
```

Inference takes image slices only. It generates the SAM point from the VM probability map, independently resizes the original image for each network (VM bicubic; SAM bilinear, both 256×256), and saves unquantized float32 probabilities alongside display masks. Tissue masks and lesion annotations are needed for synthesis or optional evaluation, not for prediction. Outputs use the 256×256 evaluation grid; mapping them into acquisition coordinates requires the corresponding spatial metadata.

## Train on your own fixed synthetic pool

Generate the synthetic pool once, then prepare an ordered manifest pairing each synthetic image with its lesion mask and untouched normal image. Use the R1 entry point:

```bash
python -m model_training.train_r1 \
  --manifest train.json --stage vm \
  --pretrained pretrained_weights/vmamba_small_e238_ema.pth \
  --output-dir runs/r1_vm --device cuda:0

python -m model_training.train_r1 \
  --manifest train.json --stage sam \
  --pretrained pretrained_weights/sam_vit_b_01ec64.pth \
  --output-dir runs/r1_sam --device cuda:0
```

See [`model_training/README.md`](model_training/README.md) for the manifest schema, sampling-plan replay, initialization, augmentation, smoke checks and resume behavior. The older per-model training scripts remain available as legacy examples; the R1 entry point above defines the revised training recipe.

## Evaluate saved probabilities

```bash
python -m evaluation.evaluate --manifest evaluation.csv --output metrics.json
```

[`evaluation/README.md`](evaluation/README.md) specifies the CSV layout and metric definitions: slice-macro Dice, case-macro pixel AP and whole-case bootstrap intervals. The default is fixed-threshold evaluation at **> 0.3**. The manuscript's retrospective *best achievable Dice* uses a separately selected shared threshold for each model/cohort; this evaluation command does not fit that threshold. Diagnosis also requires normal cases and the complete clinical cohort.

## Repository map

| Path | Purpose |
|---|---|
| [`anomaly_synthesis/`](anomaly_synthesis/) | Seeded G02 generator and anatomical branch logic |
| [`model_training/train_r1.py`](model_training/train_r1.py) | Fixed-budget R1 training on explicit image/mask pairs |
| [`model_training/r1_inference.py`](model_training/r1_inference.py) | VM prompts and SAM flip-probability averaging |
| [`model_training/samus/combo_test.py`](model_training/samus/combo_test.py) | Image-directory inference CLI |
| [`evaluation/`](evaluation/) | Saved-probability evaluation with explicit aggregation |
| [`configs/`](configs/) / [`docs/r1_protocol.md`](docs/r1_protocol.md) | Parameters, hashes and provenance |
| [`tests/`](tests/) | Synthetic regression checks without private images |

## Verification

```bash
python -m unittest discover -s tests -v
```

CPU tests cover synthesis reproducibility and frozen-generator reference outputs, training data transforms and update budgets, flipped prompts and probability averaging, and metric aggregation. The GitHub Actions workflow runs these checks. Full CUDA training and clinical-cohort reproduction require the corresponding environment and data; the CPU checks do not establish those outcomes.

## Data and upstream projects

Raw fetal brain MRI data and clinical masks are not distributed because of patient privacy constraints. The bundled synthesis example was already part of this repository; the new regression fixtures use artificial arrays.

The model implementations build on [VM-Unet](https://github.com/JCruan519/VM-UNet), [VMamba](https://github.com/MzeroMiko/VMamba), [SAMUS](https://github.com/xianlin7/SAMUS) and [Segment Anything](https://github.com/facebookresearch/segment-anything). Obtain the VMamba-small and SAM ViT-B initialization checkpoints from their respective upstream projects and observe their terms.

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

## License

See the manuscript and corresponding author for licensing terms. Upstream code and pretrained models retain their respective licensing terms.
