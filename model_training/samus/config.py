"""LEGACY EXAMPLE: use model_training/train_r1.py and samus/combo_test.py for R1.

Training configuration for fine-tuning SAMUS on GMH-IVH segmentation.

Values follow eAppendix 7: Adam optimizer, lr=1e-4, batch size 8, 20
epochs, 0.5% per-epoch subsampling (only applied when training on the
synthetic Training Dataset C — real-data training/ablation uses the full
dataset every epoch).
"""

import os
from dataclasses import dataclass


@dataclass
class SamusConfig:
    # --- data ---
    # Root directory following the LesionSegDataset layout: img/, label/,
    # MainPatient/{train,val,test}.txt.
    data_path: str = ""
    train_split: str = "train"
    val_split: str = "val"

    encoder_input_size: int = 256
    low_image_size: int = 128
    classes: int = 2

    # --- model ---
    vit_name: str = "vit_b"
    sam_ckpt: str = "./checkpoints/sam_vit_b_01ec64.pth"

    # --- optimization (eAppendix 7) ---
    batch_size: int = 8
    epochs: int = 20
    learning_rate: float = 1e-4

    # Only subsample per epoch when training on the synthetic dataset
    # (Training Dataset C); real-data training uses every sample.
    train_on_synthetic: bool = True
    per_epoch_sample_fraction: float = 0.005

    seed: int = 1442
    device: str = "cuda"
    eval_freq: int = 1
    save_freq: int = 1

    save_path: str = "./checkpoints/samus_run/"
    tensorboard_path: str = "./tensorboard/samus_run/"

    def __post_init__(self):
        os.makedirs(self.save_path, exist_ok=True)
