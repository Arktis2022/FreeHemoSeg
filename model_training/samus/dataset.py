"""Dataset for fine-tuning SAMUS on GMH-IVH lesion segmentation.

Each sample is a single 2D slice with a binary lesion mask. A point prompt
is sampled from the mask (see prompts.py) — randomly during training,
deterministically during evaluation — and a bounding box is derived from
the mask's extent (used only if the model variant consumes box prompts;
FreeHemoSeg's SAMUS uses the point prompt).

Expects a directory layout:
    <root>/img/<name>.png     -- grayscale slice
    <root>/label/<name>_mask.png -- binary lesion mask (same size as img)
    <root>/MainPatient/{train,val,test}.txt -- one filename (without
        directory) per line, listing the split membership.
"""

import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from prompts import fixed_click, random_click


def _bbox_from_mask(mask, class_id=1, img_size=256, jitter=True):
    indices = np.argwhere(mask == class_id)
    indices[:, [0, 1]] = indices[:, [1, 0]]
    if indices.shape[0] == 0:
        return np.array([-1, -1, img_size, img_size])

    min_x, max_x = indices[:, 0].min(), indices[:, 0].max()
    min_y, max_y = indices[:, 1].min(), indices[:, 1].max()
    if not jitter:
        return np.array([min_x, min_y, max_x, max_y])

    w, h = max_x - min_x + 1, max_y - min_y + 1
    shift_w = np.random.randint(int(0.95 * w), int(1.05 * w) + 1)
    shift_h = np.random.randint(int(0.95 * h), int(1.05 * h) + 1)
    cx = (min_x + max_x) // 2 + np.random.randint(-int(0.05 * w), int(0.05 * w) + 1)
    cy = (min_y + max_y) // 2 + np.random.randint(-int(0.05 * h), int(0.05 * h) + 1)

    return np.array([
        max(cx - shift_w // 2, 0), max(cy - shift_h // 2, 0),
        min(cx + shift_w // 2, img_size - 1), min(cy + shift_h // 2, img_size - 1),
    ])


class LesionSegDataset(Dataset):
    def __init__(self, root, split, img_size=256, low_res_size=128, class_id=1):
        self.root = root
        self.split = split
        self.img_size = img_size
        self.low_res_size = low_res_size
        self.class_id = class_id

        split_file = os.path.join(root, "MainPatient", f"{split}.txt")
        with open(split_file) as f:
            self.ids = [line.strip() for line in f if line.strip()]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        name = self.ids[idx]
        img = cv2.imread(os.path.join(self.root, "img", name), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(
            os.path.join(self.root, "label", name.replace(".png", "_mask.png")),
            cv2.IMREAD_GRAYSCALE,
        )
        img = cv2.resize(img, (self.img_size, self.img_size))
        full_mask = cv2.resize(mask, (self.img_size, self.img_size),
                                interpolation=cv2.INTER_NEAREST)
        low_mask = cv2.resize(mask, (self.low_res_size, self.low_res_size),
                               interpolation=cv2.INTER_NEAREST)
        full_mask = (full_mask > 0).astype(np.uint8) * self.class_id
        low_mask = (low_mask > 0).astype(np.uint8) * self.class_id

        if "train" in self.split:
            point, point_label = random_click(full_mask, self.class_id)
            bbox = _bbox_from_mask(full_mask, self.class_id, self.img_size, jitter=True)
        else:
            point, point_label = fixed_click(full_mask, self.class_id)
            bbox = _bbox_from_mask(full_mask, self.class_id, self.img_size, jitter=False)

        img_t = torch.from_numpy(img).float().unsqueeze(0) / 255.0
        full_mask_t = torch.from_numpy((full_mask == self.class_id).astype(np.float32)).unsqueeze(0)
        low_mask_t = torch.from_numpy((low_mask == self.class_id).astype(np.float32)).unsqueeze(0)

        return {
            "image": img_t,
            "label": full_mask_t,
            "low_mask": low_mask_t,
            "pt": point,
            "p_label": np.array(point_label),
            "bbox": bbox,
            "image_name": name,
        }
