"""LEGACY EXAMPLE: use model_training/train_r1.py and samus/combo_test.py for R1.

Fine-tune SAMUS for GMH-IVH lesion segmentation with point prompts.

Loads a SAM vit_b checkpoint, wraps it with the CBA-adapted image encoder
(models/segment_anything_samus), freezes everything except the newly added
adapter/CNN-branch parameters (see Samus.__init__), and fine-tunes on
point-prompted lesion segmentation.

Usage:
    python train.py --sam_ckpt checkpoints/sam_vit_b_01ec64.pth \
        --data_path /path/to/Training_Dataset_C
"""

import argparse
import os
import random
import time

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from config import SamusConfig
from dataset import LesionSegDataset
from losses import build_criterion
from models.segment_anything_samus.build_sam_us import samus_model_registry


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def get_click_prompt(batch, device):
    coords = torch.as_tensor(batch["pt"], dtype=torch.float32, device=device)
    labels = torch.as_tensor(batch["p_label"], dtype=torch.int, device=device)
    if coords.dim() == 2:
        coords, labels = coords[None, :, :], labels[None, :]
    return coords, labels


def evaluate(model, val_loader, criterion, device):
    model.eval()
    dices, losses = [], []
    with torch.no_grad():
        for batch in val_loader:
            imgs = batch["image"].to(dtype=torch.float32, device=device)
            masks = batch["low_mask"].to(dtype=torch.float32, device=device)
            pt = get_click_prompt(batch, device)

            pred = model(imgs, pt)
            losses.append(criterion(pred, masks).item())

            pred_mask = (torch.sigmoid(pred["low_res_logits"]) > 0.5).float()
            intersect = (pred_mask * masks).sum()
            dice = (2 * intersect + 1e-5) / (pred_mask.sum() + masks.sum() + 1e-5)
            dices.append(dice.item())
    return float(np.mean(dices)), float(np.mean(losses))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--sam_ckpt", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    args = parser.parse_args()

    cfg = SamusConfig(data_path=args.data_path, sam_ckpt=args.sam_ckpt)
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.learning_rate is not None:
        cfg.learning_rate = args.learning_rate

    set_seed(cfg.seed)
    device = torch.device(cfg.device)

    class ModelArgs:
        encoder_input_size = cfg.encoder_input_size
    model = samus_model_registry[cfg.vit_name](args=ModelArgs(), checkpoint=cfg.sam_ckpt)
    model.to(device)

    train_dataset = LesionSegDataset(cfg.data_path, cfg.train_split,
                                      img_size=cfg.encoder_input_size,
                                      low_res_size=cfg.low_image_size)
    val_dataset = LesionSegDataset(cfg.data_path, cfg.val_split,
                                    img_size=cfg.encoder_input_size,
                                    low_res_size=cfg.low_image_size)
    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True,
                               num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=8)

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.learning_rate, betas=(0.9, 0.999), eps=1e-8, weight_decay=0,
    )
    criterion = build_criterion(device=cfg.device)

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_trainable}")

    best_dice = 0.0
    for epoch in range(cfg.epochs):
        model.train()
        train_losses = 0.0

        if cfg.train_on_synthetic:
            n_sample = max(1, int(len(train_dataset) * cfg.per_epoch_sample_fraction))
            sampled_indices = random.sample(range(len(train_dataset)), n_sample)
            loader = DataLoader(Subset(train_dataset, sampled_indices),
                                 batch_size=cfg.batch_size, shuffle=True,
                                 num_workers=train_loader.num_workers)
        else:
            loader = train_loader

        pbar = tqdm(loader, total=len(loader))
        for batch_idx, batch in enumerate(pbar):
            imgs = batch["image"].to(dtype=torch.float32, device=device)
            masks = batch["low_mask"].to(dtype=torch.float32, device=device)
            pt = get_click_prompt(batch, device)

            pred = model(imgs, pt)
            loss = criterion(pred, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_losses += loss.item()
            pbar.set_postfix(epoch=epoch + 1, train_loss=f"{loss.item():.4f}")

        print(f"epoch [{epoch}/{cfg.epochs}], train loss: {train_losses / (batch_idx + 1):.4f}")

        if epoch % cfg.eval_freq == 0:
            mean_dice, val_loss = evaluate(model, val_loader, criterion, device)
            print(f"epoch [{epoch}/{cfg.epochs}], val loss: {val_loss:.4f}, val dice: {mean_dice:.4f}")
            if mean_dice > best_dice:
                best_dice = mean_dice
                torch.save(model.state_dict(),
                            os.path.join(cfg.save_path, f"best_epoch{epoch}_dice{mean_dice:.4f}.pth"))

        if epoch % cfg.save_freq == 0 or epoch == cfg.epochs - 1:
            torch.save(model.state_dict(), os.path.join(cfg.save_path, f"epoch{epoch}.pth"))


if __name__ == "__main__":
    main()
