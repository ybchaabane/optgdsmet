"""Synthetic fiducial image generation for testing and demos."""

from __future__ import annotations

import cv2
import numpy as np


def generate_synthetic_fiducial_image(
    image_shape: tuple[int, int],
    centers_px: list[tuple[float, float]],
    box_size_px: int = 40,
    cross_thickness_px: int = 3,
    noise_sigma: float = 3.0,
) -> np.ndarray:
    """Generate a grayscale image with dark cross-in-box fiducials on bright background."""
    height, width = image_shape
    if height <= 0 or width <= 0:
        raise ValueError("image_shape must be positive")

    image = np.full((height, width), 220, dtype=np.float32)
    half = box_size_px / 2.0

    for cx, cy in centers_px:
        x0 = int(round(cx - half))
        y0 = int(round(cy - half))
        x1 = int(round(cx + half))
        y1 = int(round(cy + half))

        cv2.rectangle(image, (x0, y0), (x1, y1), color=20, thickness=2)

        arm = int(round(0.33 * box_size_px))
        cv2.line(
            image,
            (int(round(cx - arm)), int(round(cy))),
            (int(round(cx + arm)), int(round(cy))),
            color=20,
            thickness=cross_thickness_px,
        )
        cv2.line(
            image,
            (int(round(cx)), int(round(cy - arm))),
            (int(round(cx)), int(round(cy + arm))),
            color=20,
            thickness=cross_thickness_px,
        )

    if noise_sigma > 0:
        noise = np.random.default_rng(1234).normal(0.0, noise_sigma, size=image.shape)
        image += noise.astype(np.float32)

    image = np.clip(image, 0, 255).astype(np.uint8)
    return image
