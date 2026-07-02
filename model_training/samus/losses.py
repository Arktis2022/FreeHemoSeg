"""Loss function used to fine-tune SAMUS (eAppendix 7): Dice + weighted BCE.

loss = (1 - dice_weight) * BCEWithLogitsLoss(pos_weight) + dice_weight * DiceLoss

applied to the model's low-resolution (128x128) mask logits. `pos_weight`
up-weights the (small) lesion foreground against the much larger background,
and `dice_weight=0.8` follows the SAMUS default.
"""

import torch
import torch.nn as nn


class MaskDiceLoss(nn.Module):
    def forward(self, logits, target, apply_sigmoid=False):
        if apply_sigmoid:
            logits = torch.sigmoid(logits)
        assert logits.shape == target.shape
        smooth = 1e-5
        intersect = torch.sum(logits[:, 0] * target[:, 0])
        denom = torch.sum(target[:, 0] * target[:, 0]) + torch.sum(logits[:, 0] * logits[:, 0])
        return 1 - (2 * intersect + smooth) / (denom + smooth)


class MaskDiceAndBCELoss(nn.Module):
    def __init__(self, pos_weight, dice_weight=0.8):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.dice = MaskDiceLoss()
        self.dice_weight = dice_weight

    def forward(self, model_output, target):
        """model_output: dict with key 'low_res_logits' (Samus.forward's output)."""
        logits = model_output["low_res_logits"]
        if target.dim() == 5:
            target = target.view(-1, *target.shape[2:])
            logits = logits.view(-1, *logits.shape[2:])
        loss_bce = self.bce(logits, target)
        loss_dice = self.dice(logits, target, apply_sigmoid=True)
        return (1 - self.dice_weight) * loss_bce + self.dice_weight * loss_dice


def build_criterion(device="cuda"):
    pos_weight = torch.ones([1], device=device) * 2
    return MaskDiceAndBCELoss(pos_weight=pos_weight)
