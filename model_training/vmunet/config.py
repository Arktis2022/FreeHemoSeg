"""LEGACY EXAMPLE: use model_training/train_r1.py and samus/combo_test.py for R1.

Training configuration for VM-Unet on FreeHemoSeg pseudo-anomaly data.

Values match the settings reported in eAppendix 6 of the manuscript
(Training Dataset C: 40,863 synthesized slices; AdamW, lr=0.001, batch
size 8, 10 epochs, 1% per-epoch subsampling, VMamba-small pretrained init).
"""

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class VMUnetConfig:
    # --- data ---
    # Directories produced by the anomaly_synthesis stage (Training Dataset C)
    # and the untouched normal-slice pool (Training Dataset B).
    fake_img_dir: str = ""
    fake_seg_dir: str = ""
    fake_mask_dir: str = ""
    fake_key_seg_dir: str = ""
    fake_label_dir: str = ""
    fake_limit_dir: str = ""
    good_dir: str = ""  # normal ("good") slices, paired with the fake_* set

    img_size: int = 256

    # --- model (eAppendix 6) ---
    input_channels: int = 3
    num_classes: int = 2
    depths: tuple = (2, 2, 2, 2)
    depths_decoder: tuple = (2, 2, 2, 1)
    drop_path_rate: float = 0.2
    pretrained_ckpt: str = "./pretrained_weights/vmamba_small_e238_ema.pth"

    # --- optimization (eAppendix 6) ---
    optimizer: str = "AdamW"
    lr: float = 0.001
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 1e-2

    scheduler: str = "CosineAnnealingLR"
    t_max: int = 50
    eta_min: float = 1e-5

    batch_size: int = 8
    epochs: int = 10
    # Only this fraction of Training Dataset C is sampled per epoch, to
    # mitigate overfitting to the synthesis process (eAppendix 6).
    per_epoch_sample_fraction: float = 0.01

    seed: int = 42
    num_workers: int = 4
    gpu_id: str = "0"
    print_interval: int = 10

    work_dir: str = "./runs/vmunet_fake"

    def __post_init__(self):
        os.makedirs(self.work_dir, exist_ok=True)
