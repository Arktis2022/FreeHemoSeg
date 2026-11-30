"""Data loading, epoch sampling, and training augmentation."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

STAGES = {
    "vm": {"epochs": 10, "samples": 326, "updates_per_batch": 2, "updates": 820, "seed": 42},
    "sam": {"epochs": 20, "samples": 165, "updates_per_batch": 1, "updates": 420, "seed": 1442},
}


def read_manifest(path):
    """Resolve image and mask paths relative to the manifest."""
    path = Path(path).resolve()
    value = json.loads(path.read_text())
    records = value["records"]
    if not records:
        raise ValueError("Training manifest has no records")
    resolved = []
    for row in records:
        item = dict(row)
        for key in ("synthetic_image", "lesion_mask", "normal_image"):
            source = Path(row[key])
            item[key] = str((path.parent / source).resolve())
        resolved.append(item)
    # A normal source is the sampling unit. Duplicates would silently change exposure.
    if len({r["normal_image"] for r in resolved}) != len(resolved):
        raise ValueError("Each normal source must appear once in the ordered manifest")
    return resolved


def make_plan(n_records, stage):
    """Sample sources and assign deterministic order and augmentation seeds."""
    import torch
    config = STAGES[stage]
    n_epochs, n_samples = config["epochs"], config["samples"]
    if n_records < n_samples:
        raise ValueError(f"{stage} requires at least {n_samples} source records")
    seed = config["seed"]
    membership = random.Random(seed)
    order = torch.Generator().manual_seed(seed + 20261110)
    entries = []
    for epoch in range(n_epochs):
        chosen = membership.sample(range(n_records), n_samples)
        indices = [chosen[i] for i in torch.randperm(n_samples, generator=order).tolist()]
        seeds = [int.from_bytes(hashlib.sha256(
            f"final:{seed}:{epoch}:{i}:{index}".encode()).digest()[:4], "big")
            for i, index in enumerate(indices)]
        entries.append({"epoch": epoch, "indices": indices, "augmentation_seeds": seeds})
    return {"stage": stage, "source_record_count": n_records, "batch_size": 8,
            "drop_last": False, "epochs": entries}


def load_gray(path):
    with Image.open(path) as image:
        if image.mode != "L":
            raise ValueError("Training expects grayscale (mode L) PNGs")
        return image.copy()


def sam_transform(image, mask, seed):
    """Joint image/mask augmentation and a point sampled from the transformed mask."""
    import torch
    from torchvision import transforms as T
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as F
    numpy_state, python_state = np.random.get_state(), random.getstate()
    try:
        with torch.random.fork_rng(devices=[]):
            np.random.seed(seed)
            random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            image = np.asarray(image, dtype=np.uint8)
            mask = (np.asarray(mask) > 0).astype(np.uint8)
            if np.random.rand() < .5:
                gamma = np.random.randint(10, 25) / 10.0
                image = (np.power(image / 255.0, 1.0 / gamma) * 255).astype(np.uint8)
            image, mask = F.to_pil_image(image), F.to_pil_image(mask)
            if np.random.rand() < 0.0:
                image, mask = F.hflip(image), F.hflip(mask)
            if np.random.rand() < .5:
                angle = T.RandomRotation.get_params((-30, 30))
                image, mask = F.rotate(image, angle), F.rotate(mask, angle)
            if np.random.rand() < .5:
                size = int(256 * np.random.uniform(1, 1.3))
                image = F.resize(image, (size, size), InterpolationMode.BILINEAR)
                mask = F.resize(mask, (size, size), InterpolationMode.NEAREST)
                top, left, height, width = T.RandomCrop.get_params(image, (256, 256))
                image = F.crop(image, top, left, height, width)
                mask = F.crop(mask, top, left, height, width)
            if np.random.rand() < 0.0:
                raise AssertionError("Gaussian noise is disabled")
            if np.random.rand() < .5:
                image = T.ColorJitter(contrast=(.8, 2.0))(image)
            if np.random.rand() < 0.0:
                raise AssertionError("Distortion is disabled")
            if np.random.rand() < 0.0:
                raise AssertionError("Random affine is disabled")
            image = F.resize(image, (256, 256), InterpolationMode.BILINEAR)
            mask = F.resize(mask, (256, 256), InterpolationMode.NEAREST)
            low_mask = F.resize(mask, (128, 128), InterpolationMode.NEAREST)
            full = np.asarray(mask, dtype=np.uint8)
            candidates = np.argwhere(full == 1)
            point_label = 1
            if not len(candidates):
                point_label = 0
                candidates = np.argwhere(full != 1)
            y, x = candidates[np.random.randint(len(candidates))]
            return {"image": F.to_tensor(image),
                    "mask": torch.from_numpy(np.array(full, copy=True)).float().unsqueeze(0),
                    "low_mask": torch.from_numpy(np.array(low_mask, dtype=np.uint8, copy=True)).float().unsqueeze(0),
                    "coords": torch.tensor([[float(x), float(y)]], dtype=torch.float32),
                    "point_labels": torch.tensor([point_label], dtype=torch.int)}
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


class TrainingDataset:
    def __init__(self, records, stage, entry):
        self.records, self.stage, self.entry = records, stage, entry

    def __len__(self):
        return len(self.entry["indices"])

    def __getitem__(self, position):
        import torch
        from torchvision.transforms import functional as F
        row = self.records[self.entry["indices"][position]]
        image = load_gray(row["synthetic_image"])
        mask = load_gray(row["lesion_mask"])
        if np.asarray(mask).max() > 1:
            raise ValueError("Lesion masks must be stored as uint8 0/1, not 0/255")
        if image.size != (512, 512) or mask.size != image.size:
            raise ValueError("Synthetic image and mask must be aligned 512x512 PNGs")
        if self.stage == "sam":
            return sam_transform(np.asarray(image), np.asarray(mask), self.entry["augmentation_seeds"][position])
        normal = load_gray(row["normal_image"])
        if normal.size != image.size:
            raise ValueError("Paired normal source must match the synthetic grid")
        # Resize the native 0/1 mask before converting it to a binary tensor.
        image = image.resize((256, 256), Image.Resampling.BICUBIC)
        normal = normal.resize((256, 256), Image.Resampling.BICUBIC)
        mask = mask.resize((256, 256), Image.Resampling.BICUBIC)
        return {"image": F.to_tensor(image).repeat(3, 1, 1),
                "normal": F.to_tensor(normal).repeat(3, 1, 1),
                "mask": torch.from_numpy((np.asarray(mask) > 0).copy()).float().unsqueeze(0)}
