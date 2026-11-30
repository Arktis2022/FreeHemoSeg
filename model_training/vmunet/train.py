"""LEGACY EXAMPLE: use model_training/train_r1.py and samus/combo_test.py for R1.

Train VM-Unet for coarse GMH-IVH localization on pseudo-anomaly data.

Implements the training loop described in eAppendix 6: each epoch,
subsample 1% of Training Dataset C (to avoid overfitting to the synthesis
process), then for every batch run two independent forward/backward passes:

  1. On the synthesized pseudo-hemorrhage slice, supervised by its
     synthesis lesion mask (`label`).
  2. On the paired normal ("good") slice, supervised by an all-zero mask
     (no hemorrhage) — this teaches the model to stay quiet on real normal
     tissue, not just react to any synthesis artifact.

The two passes use separate optimizer.zero_grad()/backward()/step() calls
(not a single combined loss), matching the original implementation.

Usage:
    python train.py --config config.py  # or edit VMUnetConfig defaults directly
"""

import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from config import VMUnetConfig
from dataset import FakeTrainDataset
from losses import FocalLoss
from models.vmunet.vmunet import VMUNet


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(cfg):
    model = VMUNet(
        input_channels=cfg.input_channels,
        num_classes=cfg.num_classes,
        depths=cfg.depths,
        depths_decoder=cfg.depths_decoder,
        drop_path_rate=cfg.drop_path_rate,
        load_ckpt_path=cfg.pretrained_ckpt,
    )
    model.load_from()
    return model.cuda()


def build_optimizer_scheduler(cfg, model):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, betas=cfg.betas,
        eps=cfg.eps, weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.t_max, eta_min=cfg.eta_min,
    )
    return optimizer, scheduler


def train_one_epoch(train_dataset, model, criterion, optimizer, epoch, cfg):
    model.train()
    losses = []

    # Subsample a fraction of the (large) synthetic dataset each epoch.
    n_sample = max(1, int(len(train_dataset) * cfg.per_epoch_sample_fraction))
    sampled_indices = random.sample(range(len(train_dataset)), n_sample)
    sampled_loader = DataLoader(
        Subset(train_dataset, sampled_indices),
        batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
    )

    for it, (img, seg, key_seg, mask, limit, label, good) in enumerate(sampled_loader):
        img = img.cuda().repeat_interleave(3, dim=1)
        good = good.cuda().repeat_interleave(3, dim=1)
        label = label.cuda()

        # Pass 1: synthesized pseudo-hemorrhage slice vs. its lesion mask.
        optimizer.zero_grad()
        out = model(img)
        loss_lesion = criterion(out, label)
        loss_lesion.backward()
        optimizer.step()

        # Pass 2: paired normal slice vs. an all-zero (no-hemorrhage) mask.
        optimizer.zero_grad()
        out_good = model(good)
        loss_normal = criterion(out_good, torch.zeros_like(label))
        loss_normal.backward()
        optimizer.step()

        losses.append(loss_lesion.item() + loss_normal.item())
        if it % cfg.print_interval == 0:
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"epoch {epoch} iter {it}/{len(sampled_loader)} "
                  f"loss {np.mean(losses):.4f} lr {lr_now:.6f}")

    return float(np.mean(losses))


def main(cfg):
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg.gpu_id
    set_seed(cfg.seed)

    data_transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = FakeTrainDataset(
        fake_img_dir=cfg.fake_img_dir, fake_seg_dir=cfg.fake_seg_dir,
        fake_mask_dir=cfg.fake_mask_dir, fake_key_seg_dir=cfg.fake_key_seg_dir,
        fake_label_dir=cfg.fake_label_dir, fake_limit_dir=cfg.fake_limit_dir,
        good_dir=cfg.good_dir, img_size=cfg.img_size, transform=data_transform,
    )
    print(f"Training Dataset C size: {len(train_dataset)}")

    model = build_model(cfg)
    optimizer, scheduler = build_optimizer_scheduler(cfg, model)
    criterion = FocalLoss()

    checkpoint_dir = os.path.join(cfg.work_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(1, cfg.epochs + 1):
        torch.cuda.empty_cache()
        train_loss = train_one_epoch(train_dataset, model, criterion, optimizer, epoch, cfg)
        scheduler.step()
        print(f"[epoch {epoch}/{cfg.epochs}] train loss: {train_loss:.4f}")
        torch.save(model.state_dict(), os.path.join(checkpoint_dir, "latest.pth"))

    print(f"Done. Checkpoints saved to {checkpoint_dir}")


if __name__ == "__main__":
    main(VMUnetConfig())
