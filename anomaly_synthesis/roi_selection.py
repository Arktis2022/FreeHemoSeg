"""Anatomical candidate ROIs used by the frozen G02 synthesis recipe.

The four branches are spatial sampling rules, not clinical hemorrhage grades.
Branches 1/2 exclude a tissue label AFTER dilating the joint ventricle/DGM
region, then dilate once more. They are therefore not strict tissue masks.
"""

import random

import cv2
import numpy as np

VENTRICLE_LABEL = 20
DGM_LABEL = 60
WHITE_MATTER_LABEL = 10
SCENARIO_PROBABILITIES = ((1.0 - 0.05) / 3.0,) * 3 + (0.05,)


def scenario_probabilities(q=0.05):
    """Give the white-matter branch probability q; share the rest equally."""
    if not 0 <= q <= 1:
        raise ValueError("q must lie in [0, 1]")
    # Keep the historical binary floats used by random.choices exactly.
    return (0.3, 0.3, 0.3, 0.1) if q == 0.1 else ((1.0 - q) / 3.0,) * 3 + (q,)


def _keep_largest_connected_component(binary_image):
    """Return a 0/255 mask; ties use the first OpenCV component label."""
    binary = (binary_image > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return np.zeros_like(binary)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest).astype(np.uint8) * 255


def sample_scenario(probabilities=SCENARIO_PROBABILITIES, rng=None):
    """Sample a branch with an optional local random.Random instance."""
    rng = random.Random() if rng is None else rng
    return rng.choices([1, 2, 3, 4], weights=probabilities)[0]


def generate_candidate_roi(seg, key_seg, scenario=None, dilation_iterations=3,
                           dilation_kernel_size=5, *, rng=None,
                           probabilities=SCENARIO_PROBABILITIES):
    """Return the candidate 0/255 mask and selected branch number.

    Both input maps use tissue labels multiplied by ten. Branches 1--3
    start from labels 20 and 60 in key_seg; branch 4 uses label 10 in seg.
    All branches retain only the largest 8-connected component. There is
    no additional brain-mask clipping. The final G02 recipe uses a 5x5
    kernel and three initial dilation iterations, followed by one extra
    dilation in branches 1/2 after excluding label 20/60, respectively.
    """
    if seg.ndim != 2 or seg.shape != key_seg.shape:
        raise ValueError("Tissue maps must be aligned 2D arrays")
    if scenario is None:
        scenario = sample_scenario(probabilities, rng)
    if scenario not in (1, 2, 3, 4):
        raise ValueError("scenario must be 1, 2, 3 or 4")
    if dilation_iterations < 0 or dilation_kernel_size < 1:
        raise ValueError("Dilation iterations must be nonnegative and kernel size positive")

    base = ((key_seg == VENTRICLE_LABEL) | (key_seg == DGM_LABEL)).astype(np.uint8) * 255
    kernel = np.ones((dilation_kernel_size, dilation_kernel_size), dtype=np.uint8)
    dilated = cv2.dilate(base, kernel, iterations=dilation_iterations)
    if scenario == 1:
        dilated[key_seg == VENTRICLE_LABEL] = 0
        roi = cv2.dilate(dilated, kernel, iterations=1)
    elif scenario == 2:
        dilated[key_seg == DGM_LABEL] = 0
        roi = cv2.dilate(dilated, kernel, iterations=1)
    elif scenario == 3:
        roi = dilated
    else:
        roi = (seg == WHITE_MATTER_LABEL).astype(np.uint8) * 255
    return _keep_largest_connected_component(roi), scenario
