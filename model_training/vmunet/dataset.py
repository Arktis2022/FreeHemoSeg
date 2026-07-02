"""Dataset for VM-Unet training on FreeHemoSeg pseudo-anomaly data.

Mirrors the layout produced by the anomaly_synthesis module and the original
data-prepare pipeline: each split is a set of parallel directories of
same-named PNG files (img/seg/key_seg/mask/label/limit/...).

Two dataset variants are used during training (see train.py):
  - FakeTrainDataset: synthetic (pseudo-hemorrhage) slices + their synthesis
    byproducts, plus a "good" (normal, unmodified) slice paired 1:1 by index
    for the same underlying case. Used to train on Training Dataset C.
  - RealDataset: real slices with a single ROI/label mask. Used both for the
    "true"-data ablation training mode and for good/bad test-time evaluation.
"""

import glob
import os

import numpy as np
import torch
from PIL import Image


def _list_pngs(directory):
    paths = sorted(glob.glob(os.path.join(directory, "*.png")))
    if not paths:
        raise FileNotFoundError(f"No PNG files found in {directory}")
    return paths


class FakeTrainDataset(torch.utils.data.Dataset):
    """Synthetic pseudo-hemorrhage slices + paired normal ("good") slices.

    Args:
        fake_img_dir, fake_seg_dir, fake_mask_dir, fake_key_seg_dir,
        fake_label_dir, fake_limit_dir: outputs of the anomaly synthesis
            stage (see anomaly_synthesis/run_example.py) — same-named PNGs
            in each directory.
        good_dir: normal slices (no synthesized lesion), same length and
            ordering assumed to align index-wise with the fake_* lists.
        img_size: side length the images are resized to.
        transform: torchvision-style transform applied to every image
            (typically transforms.ToTensor()).
    """

    def __init__(self, fake_img_dir, fake_seg_dir, fake_mask_dir, fake_key_seg_dir,
                 fake_label_dir, fake_limit_dir, good_dir, img_size=256, transform=None):
        self.img_paths = _list_pngs(fake_img_dir)
        self.seg_paths = _list_pngs(fake_seg_dir)
        self.mask_paths = _list_pngs(fake_mask_dir)
        self.key_seg_paths = _list_pngs(fake_key_seg_dir)
        self.label_paths = _list_pngs(fake_label_dir)
        self.limit_paths = _list_pngs(fake_limit_dir)
        self.good_paths = _list_pngs(good_dir)
        self.img_size = img_size
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def _load(self, path):
        img = Image.open(path).resize([self.img_size, self.img_size])
        return np.array(img)

    def __getitem__(self, idx):
        img = self._load(self.img_paths[idx])
        seg = self._load(self.seg_paths[idx])
        key_seg = self._load(self.key_seg_paths[idx])
        mask = self._load(self.mask_paths[idx])
        limit = self._load(self.limit_paths[idx])
        label = self._load(self.label_paths[idx])
        good = self._load(self.good_paths[idx])

        label_t = self.transform(label)
        label_t = (label_t > 0).float()

        return (self.transform(img), self.transform(seg), self.transform(key_seg),
                self.transform(mask), self.transform(limit), label_t, self.transform(good))


class RealDataset(torch.utils.data.Dataset):
    """Real (non-synthetic) slices with a single ROI/label mask.

    Used for: (a) the 'true'-data training ablation, where `roi_dir` holds
    the radiologist-annotated hemorrhage mask; (b) bad/good test-set
    evaluation, where `roi_dir` may be omitted for normal cases.
    """

    def __init__(self, img_dir, seg_dir, key_seg_dir, mask_dir, roi_dir=None,
                 img_size=256, transform=None):
        self.img_paths = _list_pngs(img_dir)
        self.seg_paths = _list_pngs(seg_dir)
        self.key_seg_paths = _list_pngs(key_seg_dir)
        self.mask_paths = _list_pngs(mask_dir)
        self.roi_paths = _list_pngs(roi_dir) if roi_dir is not None else None
        self.img_size = img_size
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def _load(self, path):
        img = Image.open(path).resize([self.img_size, self.img_size])
        return np.array(img)

    def __getitem__(self, idx):
        img = self._load(self.img_paths[idx])
        seg = self._load(self.seg_paths[idx])
        key_seg = self._load(self.key_seg_paths[idx])
        mask = self._load(self.mask_paths[idx])

        img_t, seg_t = self.transform(img), self.transform(seg)
        key_seg_t, mask_t = self.transform(key_seg), self.transform(mask)

        if self.roi_paths is not None:
            roi = self._load(self.roi_paths[idx])
            roi_t = self.transform(roi)
            roi_t = (roi_t > 0).float()
            return img_t, seg_t, key_seg_t, mask_t, roi_t, self.img_paths[idx]

        return img_t, seg_t, key_seg_t, mask_t, self.img_paths[idx]
