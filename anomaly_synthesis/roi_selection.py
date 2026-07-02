"""Candidate hemorrhage ROI selection (FreeHemoSeg, eAppendix 4).

Given a fetal brain tissue segmentation, determine the spatial region within
which a pseudo GMH-IVH lesion may be placed. Four scenarios are supported,
matching the four potential hemorrhage regions described in the paper:

  1. Ventricles + deep gray matter (DGM), with the ventricle label removed
     -> hemorrhage confined to the DGM.
  2. Ventricles + DGM, with the DGM label removed
     -> hemorrhage confined to the ventricles.
  3. Ventricles + DGM, dilated, without exclusion
     -> hemorrhage spanning both structures.
  4. White matter (Grade IV, hemorrhage extending into the parenchyma).

Scenario selection is stochastic, sampled with probabilities (0.3, 0.3, 0.3,
0.1) respectively, following eAppendix 5.
"""

import random

import cv2
import numpy as np

# Segmentation label conventions used by the FreeHemoSeg preprocessing
# pipeline (tissue labels are stored multiplied by 10).
VENTRICLE_LABEL = 20
DGM_LABEL = 60
WHITE_MATTER_LABEL = 10

SCENARIO_PROBABILITIES = (0.3, 0.3, 0.3, 0.1)


def _keep_largest_connected_component(binary_image):
    """Keep only the largest connected component of a binary uint8 image."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_image, connectivity=8
    )
    if num_labels <= 1:
        return binary_image

    largest_label = max(
        range(1, num_labels), key=lambda label: stats[label, cv2.CC_STAT_AREA]
    )
    cleaned = np.zeros_like(binary_image)
    cleaned[labels == largest_label] = 255
    return cleaned


def sample_scenario():
    """Sample one of the four hemorrhage scenarios (eAppendix 5)."""
    return random.choices([1, 2, 3, 4], weights=SCENARIO_PROBABILITIES)[0]


def generate_candidate_roi(seg, key_seg, scenario=None, dilation_iterations=5,
                            dilation_kernel_size=5):
    """Compute the candidate hemorrhage ROI for one of the four scenarios.

    Args:
        seg: Full tissue segmentation map (values are the nnU-Net labels
            multiplied by 10), used only for scenario 4 (white matter).
        key_seg: Segmentation restricted to the ventricle and DGM labels
            (values in {0, VENTRICLE_LABEL, DGM_LABEL}).
        scenario: Which of the four scenarios (1-4) to use. If None, one is
            sampled according to SCENARIO_PROBABILITIES.
        dilation_iterations: Number of dilation iterations applied to the
            ventricle+DGM region before exclusion.
        dilation_kernel_size: Size of the square dilation kernel.

    Returns:
        (roi_mask, scenario): roi_mask is a uint8 binary image (0/255) giving
        the candidate hemorrhage region; scenario is the integer used.
    """
    if scenario is None:
        scenario = sample_scenario()

    ventricle_dgm = np.zeros_like(key_seg, dtype=np.uint8)
    ventricle_dgm[key_seg == DGM_LABEL] = 255
    ventricle_dgm[key_seg == VENTRICLE_LABEL] = 255

    kernel = np.ones((dilation_kernel_size, dilation_kernel_size), np.uint8)
    dilated = cv2.dilate(ventricle_dgm, kernel, iterations=dilation_iterations)

    if scenario == 1:
        # Exclude the ventricle label -> hemorrhage confined to the DGM.
        dilated[key_seg == VENTRICLE_LABEL] = 0
        roi = cv2.dilate(dilated, kernel, iterations=1)
    elif scenario == 2:
        # Exclude the DGM label -> hemorrhage confined to the ventricles.
        dilated[key_seg == DGM_LABEL] = 0
        roi = cv2.dilate(dilated, kernel, iterations=1)
    elif scenario == 3:
        # Ventricles + DGM combined, no exclusion.
        roi = dilated
    else:
        # Grade IV: hemorrhage extending into the white matter.
        roi = np.zeros_like(seg, dtype=np.uint8)
        roi[seg == WHITE_MATTER_LABEL] = 255

    roi = _keep_largest_connected_component(roi)
    return roi.astype(np.uint8), scenario
