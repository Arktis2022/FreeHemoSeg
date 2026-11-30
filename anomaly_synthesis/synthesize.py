"""Pseudo-GMH-IVH synthesis, defaulting to the final frozen G02 recipe."""

import hashlib
import random
from dataclasses import dataclass

import cv2
import numpy as np

if __package__:
    from .random_shape import generate_shape_within_roi
    from .roi_selection import generate_candidate_roi, scenario_probabilities
else:  # Also support `python anomaly_synthesis/run_example.py ...`.
    from random_shape import generate_shape_within_roi
    from roi_selection import generate_candidate_roi, scenario_probabilities


@dataclass(frozen=True)
class SynthesisRecipe:
    q: float
    intensity_shift: float
    shape_sigma: int = 15
    dilation_iterations: int = 3


RECIPES = {
    "g02": SynthesisRecipe(q=0.05, intensity_shift=-0.1),
    "historical-b0": SynthesisRecipe(q=0.1, intensity_shift=0.0),
    "historical-aplus": SynthesisRecipe(q=0.1, intensity_shift=0.1),
}
BASE_INTENSITY_SCALE_RANGES = ((0.3, 0.4), (0.4, 0.5), (0.5, 0.6))
INTENSITY_SCALE_PROBABILITIES = (0.5, 0.25, 0.25)
STREAMS = ("branch", "shape", "intensity")


def derive_stream_seeds(pool_seed, source_id="", source_name=""):
    """Derive the three archived-style source-specific RNG seeds.

    Use stable local source keys when building a dataset. The SHA256 rule
    is `pool_seed|source_id|source_name|stream`, first eight bytes in little
    endian order. Passing an existing stream-seed mapping directly to the
    synthesis function reproduces a frozen source without renumbering it.
    """
    return {
        stream: int.from_bytes(hashlib.sha256(
            f"{int(pool_seed)}|{source_id}|{source_name}|{stream}".encode()
        ).digest()[:8], "little")
        for stream in STREAMS
    }


def synthesize_pseudo_hemorrhage(img, seg, key_seg, scenario=None,
                                final_blur_ksize=7, final_blur_sigma=30, *,
                                recipe="g02", seed=None, seeds=None):
    """Synthesize aligned uint8 2D inputs with reproducible local RNGs.

    `seed` controls all three streams. `seeds` may instead provide the exact
    branch/shape/intensity seeds from an existing frozen source catalogue.
    No global Python or NumPy RNG state is read or changed. For dataset
    generation, derive a distinct mapping for each stable source key.

    The returned lesion mask is 0/1 and the ROI is 0/255. Empty lesion masks
    are retained. G02 uses native 512x512 source slices; other dimensions
    are accepted for demos but are not the frozen training configuration.
    """
    if recipe not in RECIPES:
        raise ValueError(f"Unknown recipe {recipe!r}; choose from {tuple(RECIPES)}")
    if any(a.ndim != 2 or a.shape != img.shape or a.dtype != np.uint8
           for a in (img, seg, key_seg)):
        raise ValueError("Inputs must be aligned 2D uint8 arrays")
    if final_blur_ksize < 1 or final_blur_ksize % 2 != 1:
        raise ValueError("Final blur kernel size must be a positive odd integer")
    if seed is not None and seeds is not None:
        raise ValueError("Provide seed or seeds, not both")
    if seeds is None:
        if seed is None:
            seed = int(np.random.SeedSequence().entropy)
        seeds = derive_stream_seeds(seed)
    if set(seeds) != set(STREAMS):
        raise ValueError("seeds must contain exactly branch, shape and intensity")
    seeds = {key: int(value) for key, value in seeds.items()}
    if any(value < 0 for value in seeds.values()):
        raise ValueError("Stream seeds must be nonnegative")

    config = RECIPES[recipe]
    probabilities = scenario_probabilities(config.q)
    roi, scenario = generate_candidate_roi(
        seg, key_seg, scenario=scenario, dilation_iterations=config.dilation_iterations,
        probabilities=probabilities, rng=random.Random(seeds["branch"]),
    )
    lesion, attempts = generate_shape_within_roi(
        img.shape, roi, blur_sigma=config.shape_sigma,
        rng=np.random.default_rng(seeds["shape"]), return_attempts=True,
    )
    intensity_rng = np.random.default_rng(seeds["intensity"])
    regime = int(intensity_rng.choice(3, p=INTENSITY_SCALE_PROBABILITIES))
    low, high = BASE_INTENSITY_SCALE_RANGES[regime]
    factors = intensity_rng.uniform(low, high, size=img.shape)
    raw = img.astype(np.float64)
    # Preserve the frozen arithmetic: sample the base interval, THEN shift.
    darkened = raw * (1 - lesion) + raw * (factors + config.intensity_shift) * lesion
    generated = np.clip(cv2.GaussianBlur(
        darkened, (final_blur_ksize, final_blur_ksize), final_blur_sigma
    ), 0, 255).astype(np.uint8)
    # No contour blend, alpha mask, or lesion-only boundary blur is applied.
    return {
        "image": generated, "lesion_mask": lesion, "roi_mask": roi,
        "scenario": scenario,
        "metadata": {
            "recipe": recipe, "stream_seeds": seeds, "q": config.q,
            "branch_probabilities": list(probabilities), "scenario": scenario,
            "shape_sigma": config.shape_sigma, "shape_attempts": attempts,
            "dilation_iterations": config.dilation_iterations,
            "intensity_regime": regime, "base_intensity_range": [low, high],
            "intensity_shift": config.intensity_shift,
            "final_blur_ksize": final_blur_ksize, "final_blur_sigma": final_blur_sigma,
            "empty_lesion": not bool(np.any(lesion)),
        },
    }
