"""Microscope image loading helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


def load_microscope_image(path: Path) -> np.ndarray:
    """Load microscope image into a NumPy array."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Failed to read microscope image: {path}")
    return image


@dataclass(frozen=True)
class ImageCorrectionResult:
    """Result of deterministic microscope image auto-correction."""

    image: np.ndarray
    metadata: dict[str, float]


def _to_gray_u8(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError("Unsupported microscope image shape.")

    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def auto_correct_microscope_image(
    image: np.ndarray,
    enable_flat_field: bool = True,
    enable_clahe: bool = True,
    denoise_ksize: int = 3,
) -> ImageCorrectionResult:
    """Apply deterministic preprocessing for robust fiducial detection/registration."""
    gray = _to_gray_u8(image)
    out = gray.astype(np.float32)
    metadata: dict[str, float] = {
        "input_mean": float(np.mean(gray)),
        "input_std": float(np.std(gray)),
    }

    if enable_flat_field:
        h, w = gray.shape
        sigma = max(8.0, 0.08 * min(float(h), float(w)))
        background = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma, sigmaY=sigma)
        out = out - background + float(np.mean(background))
        metadata["flat_field_sigma_px"] = float(sigma)

    out = cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX)
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    if denoise_ksize >= 3 and denoise_ksize % 2 == 1:
        out_u8 = cv2.medianBlur(out_u8, denoise_ksize)
        metadata["median_blur_ksize"] = float(denoise_ksize)

    if enable_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        out_u8 = clahe.apply(out_u8)
        metadata["clahe_clip_limit"] = 2.0

    metadata["output_mean"] = float(np.mean(out_u8))
    metadata["output_std"] = float(np.std(out_u8))
    return ImageCorrectionResult(image=out_u8, metadata=metadata)
