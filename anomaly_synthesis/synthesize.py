"""Pseudo GMH-IVH slice synthesis (FreeHemoSeg, Figure 1B / eAppendix 3-5).

Given one normal 2D fetal brain T2-weighted slice and its tissue
segmentation, synthesizes a pseudo GMH-IVH slice by:

  1. Selecting a candidate hemorrhage region from anatomical priors
     (roi_selection.generate_candidate_roi).
  2. Generating a random lesion shape confined to that region
     (random_shape.generate_shape_within_roi).
  3. Darkening the lesion region to mimic T2-weighted hemorrhage
     hypointensity, with a per-pixel intensity scale randomly drawn from one
     of three ranges (0.3-0.4, 0.4-0.5, 0.5-0.6), matching the intensity
     scaling described in eAppendix 3.
  4. Smoothing the lesion boundary and applying a final Gaussian blur for
     visual realism.

This module intentionally has no I/O of its own beyond taking numpy arrays
in and returning numpy arrays out — see run_example.py for a script that
reads/writes PNG files using this module.
"""

import cv2
import numpy as np

from boundary_smoothing import blur_lesion_boundary
from random_shape import generate_shape_within_roi
from roi_selection import generate_candidate_roi

# Three possible noise-intensity regimes for the lesion darkening factor,
# sampled with probabilities (1/2, 1/4, 1/4) as in eAppendix 3.
INTENSITY_SCALE_RANGES = [(0.3, 0.4), (0.4, 0.5), (0.5, 0.6)]
INTENSITY_SCALE_PROBABILITIES = [0.5, 0.25, 0.25]


def synthesize_pseudo_hemorrhage(img, seg, key_seg, scenario=None,
                                  final_blur_ksize=7, final_blur_sigma=30):
    """Synthesize one pseudo GMH-IVH slice from a normal slice.

    Args:
        img: 2D uint8 grayscale brain slice (0-255).
        seg: 2D uint8 full tissue segmentation (nnU-Net labels x10).
        key_seg: 2D uint8 segmentation restricted to ventricle/DGM labels
            (values in {0, 20, 60}).
        scenario: Optional fixed hemorrhage scenario (1-4); if None, sampled
            according to roi_selection.SCENARIO_PROBABILITIES.
        final_blur_ksize: Kernel size for the final Gaussian blur.
        final_blur_sigma: Sigma for the final Gaussian blur.

    Returns:
        dict with keys:
            'image': synthesized pseudo GMH-IVH slice (uint8, same shape as img).
            'lesion_mask': binary uint8 mask (0/1) of the synthesized lesion.
            'roi_mask': binary uint8 mask (0/255) of the candidate hemorrhage
                region used to constrain the lesion shape.
            'scenario': integer scenario id (1-4) actually used.
    """
    img = img.astype(np.float64)
    roi_mask, scenario = generate_candidate_roi(seg, key_seg, scenario=scenario)
    lesion_mask = generate_shape_within_roi(img.shape, roi_mask)

    scale_idx = np.random.choice(
        len(INTENSITY_SCALE_RANGES), p=INTENSITY_SCALE_PROBABILITIES
    )
    low, high = INTENSITY_SCALE_RANGES[scale_idx]
    intensity_scale = lesion_mask * np.random.uniform(low, high, lesion_mask.shape)

    darkened = img * (1 - lesion_mask) + img * intensity_scale
    smoothed = blur_lesion_boundary(darkened, lesion_mask)
    synthesized = cv2.GaussianBlur(
        smoothed, (final_blur_ksize, final_blur_ksize), final_blur_sigma
    )
    synthesized = np.clip(synthesized, 0, 255).astype(np.uint8)

    return {
        "image": synthesized,
        "lesion_mask": lesion_mask.astype(np.uint8),
        "roi_mask": roi_mask,
        "scenario": scenario,
    }
