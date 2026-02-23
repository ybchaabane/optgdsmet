"""Microscope image loading helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_microscope_image(path: Path) -> np.ndarray:
    """Load microscope image into a NumPy array."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Failed to read microscope image: {path}")
    return image
