"""Random lesion shape generation (FreeHemoSeg, eAppendix 5).

Generates a random binary shape mask confined to a given region of interest,
using the uniform-noise-based method adapted from Zhang et al. (Unsupervised
Liver Tumor Segmentation with Pseudo Anomaly Synthesis, MICCAI SASHIMI 2023).

Pipeline:
    1. Uniform random noise image.
    2. Gaussian blur to control the characteristic size of the shape.
    3. Rescale to the full [0, 255] dynamic range.
    4. Threshold to binarize.
    5. Morphological opening + closing to remove speckle and fill holes.
    6. Intersect with the ROI mask so the shape stays within the target
       anatomical region.
"""

import cv2
import numpy as np
import skimage.exposure
from numpy.random import default_rng


def generate_random_shape(shape, roi_mask=None, blur_sigma=15, threshold=200,
                           morph_kernel_size=9):
    """Generate one random binary shape mask.

    Args:
        shape: (height, width) of the output mask.
        roi_mask: Optional binary mask (nonzero = allowed region) that the
            generated shape is confined to. If None, the shape may occupy
            any part of the image.
        blur_sigma: Gaussian blur sigma; larger values produce larger,
            smoother blobs.
        threshold: Binarization threshold applied to the rescaled noise.
        morph_kernel_size: Size of the elliptical structuring element used
            for the opening/closing cleanup step.

    Returns:
        Binary uint8 mask (0/1) of the given shape.
    """
    height, width = shape
    rng = default_rng()

    noise = rng.integers(0, 255, (height, width), np.uint8, endpoint=True)
    blurred = cv2.GaussianBlur(
        noise, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma,
        borderType=cv2.BORDER_DEFAULT,
    )
    stretched = skimage.exposure.rescale_intensity(
        blurred, in_range="image", out_range=(0, 255)
    ).astype(np.uint8)
    binary = cv2.threshold(stretched, threshold, 255, cv2.THRESH_BINARY)[1]

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (morph_kernel_size, morph_kernel_size)
    )
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    if roi_mask is not None:
        roi_binary = (roi_mask > 0).astype(np.uint8)
        cleaned = cleaned * roi_binary

    return (cleaned > 0).astype(np.uint8)


def generate_shape_within_roi(shape, roi_mask, max_attempts=15, **kwargs):
    """Repeatedly sample a random shape until it overlaps the ROI.

    Small ROIs (e.g. a thin ventricle slice) may not intersect any single
    random-noise draw, so this resamples up to `max_attempts` times before
    giving up and returning an empty mask.
    """
    for _ in range(max_attempts):
        mask = generate_random_shape(shape, roi_mask=roi_mask, **kwargs)
        if mask.sum() > 0:
            return mask
    return np.zeros(shape, dtype=np.uint8)
