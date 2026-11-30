"""Generate a pseudo-hemorrhage image and its training mask."""

import hashlib
import random

import cv2
import numpy as np

if __package__:
    from .random_shape import generate_shape_within_roi
    from .roi_selection import generate_candidate_roi
else:
    from random_shape import generate_shape_within_roi
    from roi_selection import generate_candidate_roi


INTENSITY_RANGES = ((0.3, 0.4), (0.4, 0.5), (0.5, 0.6))
INTENSITY_PROBABILITIES = (0.5, 0.25, 0.25)
INTENSITY_OFFSET = -0.1


def _stream_seeds(seed):
    # Independent streams keep shape retries from changing the intensity draw.
    return {
        name: int.from_bytes(hashlib.sha256(
            f"{int(seed)}|||{name}".encode()
        ).digest()[:8], "little")
        for name in ("branch", "shape", "intensity")
    }


def synthesize_pseudo_hemorrhage(img, seg, key_seg, scenario=None, *, seed=None):
    """Synthesize aligned 2D uint8 arrays using a reproducible local seed.

    img is a normal T2-weighted slice. seg uses tissue labels multiplied by
    ten; key_seg contains ventricle (20) and deep gray matter (60). The
    method uses native 512x512 inputs; other sizes are accepted for examples.
    Returns image, lesion_mask (0/1), roi_mask (0/255), and scenario (1--4).
    Empty lesion masks are retained after 15 unsuccessful shape attempts.
    """
    if any(a.ndim != 2 or a.shape != img.shape or a.dtype != np.uint8
           for a in (img, seg, key_seg)):
        raise ValueError("Inputs must be aligned 2D uint8 arrays")
    if seed is None:
        seed = int(np.random.SeedSequence().entropy)
    seeds = _stream_seeds(seed)
    roi, scenario = generate_candidate_roi(
        seg, key_seg, scenario=scenario, rng=random.Random(seeds["branch"])
    )
    lesion = generate_shape_within_roi(
        img.shape, roi, rng=np.random.default_rng(seeds["shape"])
    )
    intensity_rng = np.random.default_rng(seeds["intensity"])
    regime = int(intensity_rng.choice(3, p=INTENSITY_PROBABILITIES))
    low, high = INTENSITY_RANGES[regime]
    factors = intensity_rng.uniform(low, high, size=img.shape)
    raw = img.astype(np.float64)
    # Draw from the base interval before adding the offset to preserve rounding.
    darkened = raw * (1 - lesion) + raw * (factors + INTENSITY_OFFSET) * lesion
    generated = np.clip(cv2.GaussianBlur(darkened, (7, 7), 30), 0, 255).astype(np.uint8)
    return {"image": generated, "lesion_mask": lesion,
            "roi_mask": roi, "scenario": scenario}
