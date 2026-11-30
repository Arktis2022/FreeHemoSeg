"""Random lesion shapes with the exact frozen G02 pixel operations."""

import cv2
import numpy as np


def generate_random_shape(shape, roi_mask=None, blur_sigma=15, threshold=200,
                          morph_kernel_size=9, *, rng=None):
    """Draw one uint8 0/1 mask using a caller-owned NumPy Generator.

    Noise is uint8 uniform over 0..255 inclusive. Gaussian blur is followed
    by an explicit float64 full-range stretch, threshold >200, elliptical
    9x9 opening then closing, and finally intersection with the ROI.
    """
    rng = np.random.default_rng() if rng is None else rng
    noise = rng.integers(0, 256, size=shape, dtype=np.uint8)
    blurred = cv2.GaussianBlur(noise, (0, 0), sigmaX=float(blur_sigma),
                               sigmaY=float(blur_sigma), borderType=cv2.BORDER_DEFAULT)
    low, high = float(np.min(blurred)), float(np.max(blurred))
    if high > low:
        stretched = np.clip((blurred.astype(np.float64) - low) * (255.0 / (high - low)),
                            0, 255).astype(np.uint8)
    else:
        stretched = np.zeros_like(blurred)
    binary = cv2.threshold(stretched, int(threshold), 255, cv2.THRESH_BINARY)[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (morph_kernel_size, morph_kernel_size))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    mask = cleaned > 0
    if roi_mask is not None:
        if roi_mask.shape != tuple(shape):
            raise ValueError("ROI and requested shape must match")
        mask &= roi_mask > 0
    return mask.astype(np.uint8)


def generate_shape_within_roi(shape, roi_mask, max_attempts=15, *, rng=None,
                              return_attempts=False, **kwargs):
    """Try up to 15 successive draws; retain an empty result if all fail.

    The same RNG is advanced across retries. Never reseed inside this loop.
    Empty candidate ROIs follow the same retry policy as the frozen recipe.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    rng = np.random.default_rng() if rng is None else rng
    for attempt in range(1, max_attempts + 1):
        mask = generate_random_shape(shape, roi_mask=roi_mask, rng=rng, **kwargs)
        if np.any(mask):
            break
    return (mask, attempt) if return_attempts else mask
