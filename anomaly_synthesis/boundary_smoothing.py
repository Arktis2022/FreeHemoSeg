"""Boundary smoothing utilities for pseudo-hemorrhage compositing."""

import cv2
import numpy as np


def blur_lesion_boundary(image, mask, blur_size=7, sigma=20):
    """Smooth the boundary of `mask` on `image` via a per-contour soft blend.

    For each connected contour of the mask, a locally blurred alpha layer is
    built and used to blend the (already-darkened) lesion region back into
    the surrounding tissue, softening the hard edge left by binary masking.
    """
    binary_mask = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    blended = image.copy()
    for contour in contours:
        stencil = np.zeros(image.shape, dtype=np.uint8)
        cv2.drawContours(stencil, [contour], -1, 255, thickness=cv2.FILLED)
        blurred_stencil = cv2.GaussianBlur(stencil, (blur_size, blur_size), sigma)

        alpha = blurred_stencil.astype(np.float64) / 255
        foreground = alpha * image.astype(np.float64)
        background = (1.0 - alpha) * blended.astype(np.float64)
        blended = (foreground + background).astype(np.uint8)

    return blended
