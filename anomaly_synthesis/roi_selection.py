"""Select an anatomical region for pseudo-hemorrhage synthesis."""

import random

import cv2
import numpy as np

VENTRICLE_LABEL = 20
DGM_LABEL = 60
WHITE_MATTER_LABEL = 10
SCENARIO_PROBABILITIES = ((1.0 - 0.05) / 3.0,) * 3 + (0.05,)


def _keep_largest_connected_component(binary_image):
    """Return a 0/255 mask; ties use the first OpenCV component label."""
    binary = (binary_image > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return np.zeros_like(binary)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest).astype(np.uint8) * 255


def generate_candidate_roi(seg, key_seg, scenario=None, *, rng=None):
    """Return the candidate 0/255 mask and selected branch number.

    Branches 1--3 start from the joint ventricle/DGM mask dilated three
    times with a 5x5 kernel. Branches 1/2 remove label 20/60, respectively,
    then dilate once more. Branch 3 keeps the joint region. Branch 4 uses
    white matter. Each retains the largest 8-connected component.

    The extra dilation can enter the excluded tissue again, so branches
    1/2 are candidate regions rather than strict tissue-only masks.
    """
    if seg.ndim != 2 or seg.shape != key_seg.shape:
        raise ValueError("Tissue maps must be aligned 2D arrays")
    if scenario is None:
        rng = random.Random() if rng is None else rng
        scenario = rng.choices([1, 2, 3, 4], weights=SCENARIO_PROBABILITIES)[0]
    if scenario not in (1, 2, 3, 4):
        raise ValueError("scenario must be 1, 2, 3 or 4")

    base = ((key_seg == VENTRICLE_LABEL) | (key_seg == DGM_LABEL)).astype(np.uint8) * 255
    kernel = np.ones((5, 5), dtype=np.uint8)
    dilated = cv2.dilate(base, kernel, iterations=3)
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
