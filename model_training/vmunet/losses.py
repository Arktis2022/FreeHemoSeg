"""Loss function used to train VM-Unet (FocalLoss, per eAppendix 6).

Standard multi-class focal loss (Lin et al., 2017), adapted from
https://github.com/Hsuxu/Loss_ToolBox-PyTorch/blob/master/FocalLoss/FocalLoss.py
"""

import numpy as np
import torch
import torch.nn as nn


class FocalLoss(nn.Module):
    """Focal_Loss = -alpha * (1 - pt)^gamma * log(pt).

    Args:
        gamma: focusing parameter; higher values down-weight easy examples more.
        alpha: optional per-class weight (float for binary balance_index-vs-rest,
            or a list/array of length num_classes).
        balance_index: which class `alpha` (if a float) applies to.
        smooth: label smoothing applied to the one-hot target.
    """

    def __init__(self, alpha=None, gamma=2, balance_index=0, smooth=1e-5, size_average=True):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.balance_index = balance_index
        self.smooth = smooth
        self.size_average = size_average
        if self.smooth is not None and not (0 <= self.smooth <= 1.0):
            raise ValueError("smooth value should be in [0,1]")

    def forward(self, logit, target):
        num_class = logit.shape[1]

        if logit.dim() > 2:
            # N,C,d1,d2 -> N,C,m (m=d1*d2*...) -> N*m,C
            logit = logit.view(logit.size(0), logit.size(1), -1)
            logit = logit.permute(0, 2, 1).contiguous()
            logit = logit.view(-1, logit.size(-1))

        target = torch.squeeze(target, 1).contiguous().view(-1, 1)

        alpha = self.alpha
        if alpha is None:
            alpha = torch.ones(num_class, 1)
        elif isinstance(alpha, (list, np.ndarray)):
            alpha = torch.FloatTensor(alpha).view(num_class, 1)
            alpha = alpha / alpha.sum()
        elif isinstance(alpha, float):
            base = torch.ones(num_class, 1) * (1 - alpha)
            base[self.balance_index] = alpha
            alpha = base
        else:
            raise TypeError("Unsupported alpha type")
        alpha = alpha.to(logit.device)

        idx = target.cpu().long()
        one_hot_key = torch.zeros(target.size(0), num_class).scatter_(1, idx, 1).to(logit.device)
        if self.smooth:
            one_hot_key = torch.clamp(one_hot_key, self.smooth / (num_class - 1), 1.0 - self.smooth)

        pt = (one_hot_key * logit).sum(1) + self.smooth
        logpt = pt.log()

        sample_alpha = torch.squeeze(alpha[idx])
        loss = -sample_alpha * torch.pow(1 - pt, self.gamma) * logpt

        return loss.mean() if self.size_average else loss.sum()
