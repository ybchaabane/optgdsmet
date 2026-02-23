"""Tests for deterministic microscope image auto-correction."""

from __future__ import annotations

import numpy as np

from optgdsmet.vision.microscope import auto_correct_microscope_image


def test_auto_correct_microscope_image_returns_u8_and_metadata() -> None:
    """Auto-correction should produce uint8 grayscale output and stats metadata."""
    h, w = 220, 300
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    img = 80.0 + 90.0 * xx + 40.0 * yy
    img += np.random.default_rng(3).normal(0.0, 4.0, size=img.shape).astype(np.float32)
    img_u8 = np.clip(img, 0, 255).astype(np.uint8)

    result = auto_correct_microscope_image(img_u8)
    assert result.image.dtype == np.uint8
    assert result.image.shape == img_u8.shape
    assert "input_std" in result.metadata
    assert "output_std" in result.metadata
    assert result.metadata["output_std"] > 0.0
