"""Point-prompt sampling from a ground-truth lesion mask (used to train SAMUS).

Following the original SAMUS training recipe: a single foreground pixel is
drawn uniformly at random from the lesion mask and used as the point prompt
fed to the prompt encoder. If the mask has no foreground pixels, a
background point is sampled instead and labeled negative (0) rather than
positive (1).
"""

import numpy as np


def random_click(mask, class_id=1):
    """Sample one point prompt uniformly at random from the mask.

    Args:
        mask: 2D array where pixels equal to `class_id` mark the lesion.
        class_id: label value identifying the foreground/lesion class.

    Returns:
        (point, label): point is a (1, 2) array of (x, y) coordinates;
        label is a length-1 list, 1 if the point falls on the lesion class,
        0 if the mask had no foreground pixels (fallback to a background
        point).
    """
    indices = np.argwhere(mask == class_id)
    indices[:, [0, 1]] = indices[:, [1, 0]]  # (row, col) -> (x, y)
    point_label = 1
    if len(indices) == 0:
        point_label = 0
        indices = np.argwhere(mask != class_id)
        indices[:, [0, 1]] = indices[:, [1, 0]]
    point = indices[np.random.randint(len(indices))]
    return point[np.newaxis, :], [point_label]


def fixed_click(mask, class_id=1):
    """Deterministic variant of random_click, for reproducible evaluation."""
    indices = np.argwhere(mask == class_id)
    indices[:, [0, 1]] = indices[:, [1, 0]]
    point_label = 1
    if len(indices) == 0:
        point_label = 0
        indices = np.argwhere(mask != class_id)
        indices[:, [0, 1]] = indices[:, [1, 0]]
    point = indices[len(indices) // 2]
    return point[np.newaxis, :], [point_label]
