"""Tests for microscope image loading and preprocessing."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from optgdsmet.config import PreprocessingConfig, _parse_preprocessing_config
from optgdsmet.vision.microscope import (
    ImageCorrectionResult,
    _correct_flat_field_gaussian,
    _correct_flat_field_tophat,
    _correct_hot_pixels,
    _denoise,
    _remove_scan_stripes,
    auto_correct_microscope_image,
    load_microscope_image,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_gradient_image(h: int = 220, w: int = 300, noise_std: float = 4.0) -> np.ndarray:
    """Return a uint8 gradient image with additive Gaussian noise."""
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    img = 80.0 + 90.0 * xx + 40.0 * yy
    img += np.random.default_rng(3).normal(0.0, noise_std, size=img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Legacy / regression tests
# ---------------------------------------------------------------------------


def test_auto_correct_microscope_image_returns_u8_and_metadata() -> None:
    """auto_correct should produce uint8 grayscale output and stats metadata."""
    img_u8 = _make_gradient_image()
    result = auto_correct_microscope_image(img_u8)
    assert result.image.dtype == np.uint8
    assert result.image.shape == img_u8.shape
    assert "input_std" in result.metadata
    assert "output_std" in result.metadata
    assert result.metadata["output_std"] > 0.0


def test_auto_correct_result_has_steps_applied() -> None:
    """steps_applied should list every enabled preprocessing step."""
    img_u8 = _make_gradient_image()
    cfg = PreprocessingConfig(
        enable_flat_field=True,
        enable_denoising=True,
        enable_clahe=True,
    )
    result = auto_correct_microscope_image(img_u8, preprocessing=cfg)
    assert isinstance(result.steps_applied, tuple)
    assert "flat_field" in result.steps_applied
    assert "denoising" in result.steps_applied
    assert "clahe" in result.steps_applied


# ---------------------------------------------------------------------------
# Hot-pixel correction
# ---------------------------------------------------------------------------


def test_hot_pixel_correction_replaces_outliers() -> None:
    """Injected hot pixels should be replaced by the local median value."""
    img = np.full((64, 64), 128, dtype=np.uint8)
    hot_coords = [(10, 10), (30, 40), (55, 5)]
    for r, c in hot_coords:
        img[r, c] = 255  # saturated hot pixel

    corrected, count = _correct_hot_pixels(img, threshold_sigma=3.0)
    assert count >= len(hot_coords), "Expected at least as many replaced pixels as injected"
    for r, c in hot_coords:
        assert corrected[r, c] < 250, f"Hot pixel at ({r},{c}) was not corrected"


def test_hot_pixel_correction_leaves_normal_pixels() -> None:
    """Normal pixels should be unchanged (or very close) after correction."""
    img = _make_gradient_image(h=64, w=64, noise_std=2.0)
    corrected, count = _correct_hot_pixels(img, threshold_sigma=7.0)
    # No injected hot pixels → very few replacements expected on a smooth image
    assert count < 10, f"Too many pixels replaced ({count}) on a smooth gradient image"


# ---------------------------------------------------------------------------
# Scan-stripe removal
# ---------------------------------------------------------------------------


def test_stripe_removal_reduces_row_variance() -> None:
    """Adding a row-mean stripe pattern and then removing it should lower row-mean std."""
    rng = np.random.default_rng(42)
    img = np.full((80, 100), 128, dtype=np.uint8)
    # Inject row stripes: random per-row offset
    stripe = rng.integers(-30, 30, size=(80, 1), dtype=np.int32)
    stripe_img = np.clip(img.astype(np.int32) + stripe, 0, 255).astype(np.uint8)

    row_means_before = stripe_img.mean(axis=1)
    corrected = _remove_scan_stripes(stripe_img, axis="row")
    row_means_after = corrected.mean(axis=1)

    assert row_means_after.std() < row_means_before.std(), (
        "Row-mean stripe removal should reduce inter-row mean variance"
    )


def test_stripe_removal_axis_col() -> None:
    """Column-stripe removal should reduce column-mean variance."""
    rng = np.random.default_rng(7)
    img = np.full((80, 100), 128, dtype=np.uint8)
    stripe = rng.integers(-30, 30, size=(1, 100), dtype=np.int32)
    stripe_img = np.clip(img.astype(np.int32) + stripe, 0, 255).astype(np.uint8)

    col_means_before = stripe_img.mean(axis=0)
    corrected = _remove_scan_stripes(stripe_img, axis="col")
    col_means_after = corrected.mean(axis=0)

    assert col_means_after.std() < col_means_before.std()


# ---------------------------------------------------------------------------
# Flat-field / vignetting correction
# ---------------------------------------------------------------------------


def test_gaussian_flatfield_flattens_gradient() -> None:
    """Gaussian flat-field correction should reduce the intensity gradient."""
    img = _make_gradient_image(h=200, w=200, noise_std=0.0)
    std_before = float(np.std(img.astype(np.float32)))
    corrected = _correct_flat_field_gaussian(img, sigma_px=40.0)
    std_after = float(np.std(corrected.astype(np.float32)))
    assert std_after < std_before, (
        "Gaussian flat-field should reduce intensity std on a gradient image"
    )


def test_tophat_flatfield_flattens_vignette() -> None:
    """Top-hat flat-field correction should reduce uneven illumination."""
    h, w = 128, 128
    y, x = np.ogrid[:h, :w]
    cy, cx = h // 2, w // 2
    radial = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    vignette = np.clip(200 - 1.2 * radial, 50, 255).astype(np.uint8)

    corrected = _correct_flat_field_tophat(vignette, radius_px=48)
    # After correction the gradient along any row should be smaller
    row_grad_before = float(np.abs(np.diff(vignette[cy].astype(np.float32))).mean())
    row_grad_after = float(np.abs(np.diff(corrected[cy].astype(np.float32))).mean())
    assert row_grad_after < row_grad_before, (
        "Top-hat correction should reduce radial intensity gradient"
    )


# ---------------------------------------------------------------------------
# Denoising
# ---------------------------------------------------------------------------


def test_bilateral_preserves_edges() -> None:
    """Bilateral filter should not significantly smooth a sharp step edge."""
    img = np.zeros((64, 64), dtype=np.uint8)
    img[:, 32:] = 200  # hard vertical edge at column 32

    denoised = _denoise(
        img,
        method="bilateral",
        bilateral_d=9,
        bilateral_sigma_color=75.0,
        bilateral_sigma_space=75.0,
    )
    # The edge column should remain clearly visible
    left_mean = float(denoised[:, 28].mean())
    right_mean = float(denoised[:, 36].mean())
    assert right_mean - left_mean > 100, (
        "Bilateral filter should preserve a sharp step edge (contrast > 100)"
    )


def test_median_denoise_removes_salt_and_pepper() -> None:
    """Median blur should remove salt-and-pepper noise."""
    rng = np.random.default_rng(0)
    img = np.full((64, 64), 128, dtype=np.uint8)
    # 5% noise density: isolated enough that a 3×3 median cleans them reliably
    noise_mask = rng.random(img.shape) < 0.05
    img[noise_mask] = rng.integers(0, 2, size=noise_mask.sum()) * 255

    denoised = _denoise(img, method="median", ksize=3)
    # After denoising, most pixels should be very close to 128
    close_to_128 = np.abs(denoised.astype(np.int32) - 128) < 20
    assert close_to_128.mean() > 0.98, (
        "Median blur should remove >98% of isolated salt-and-pepper pixels"
    )


def test_nlm_denoise_runs_without_error() -> None:
    """Non-local means should run and return a uint8 image of the same shape."""
    img = _make_gradient_image(h=64, w=64, noise_std=15.0)
    result = _denoise(img, method="nlm", nlm_h=10.0)
    assert result.dtype == np.uint8
    assert result.shape == img.shape


def test_denoise_unknown_method_raises() -> None:
    """An unknown denoising method name should raise ValueError."""
    img = _make_gradient_image(h=32, w=32)
    with pytest.raises(ValueError, match="Unknown denoising method"):
        _denoise(img, method="fft_magic")


# ---------------------------------------------------------------------------
# 16-bit image handling
# ---------------------------------------------------------------------------


def test_load_microscope_image_converts_16bit(tmp_path: pytest.TempPathFactory) -> None:
    """load_microscope_image should downscale 16-bit TIFFs to uint8."""
    import cv2

    img16 = np.linspace(0, 65535, 64 * 64, dtype=np.uint16).reshape(64, 64)
    p = tmp_path / "test16.tif"
    cv2.imwrite(str(p), img16)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = load_microscope_image(p)

    assert loaded.dtype == np.uint8, "16-bit image should be converted to uint8"
    assert loaded.shape == img16.shape
    # A UserWarning about 16-bit conversion should have been issued
    assert any("16-bit" in str(w.message) for w in caught), "Expected a 16-bit warning"


# ---------------------------------------------------------------------------
# PreprocessingConfig integration
# ---------------------------------------------------------------------------


def test_preprocessing_no_steps_skips_all() -> None:
    """Disabling all sub-steps should still return a valid uint8 image."""
    img = _make_gradient_image()
    cfg = PreprocessingConfig(
        enable_hot_pixel_correction=False,
        enable_stripe_removal=False,
        enable_flat_field=False,
        enable_denoising=False,
        enable_clahe=False,
    )
    result = auto_correct_microscope_image(img, preprocessing=cfg)
    assert result.image.dtype == np.uint8
    assert result.image.shape == img.shape
    # No optional steps — steps_applied should be empty (only normalisation runs)
    assert result.steps_applied == ()


def test_preprocessing_all_steps_run() -> None:
    """Enabling all sub-steps should populate steps_applied with all names."""
    img = _make_gradient_image()
    cfg = PreprocessingConfig(
        enable_hot_pixel_correction=True,
        enable_stripe_removal=True,
        enable_flat_field=True,
        enable_denoising=True,
        enable_clahe=True,
    )
    result = auto_correct_microscope_image(img, preprocessing=cfg)
    expected = {"hot_pixel_correction", "stripe_removal", "flat_field", "denoising", "clahe"}
    assert expected == set(result.steps_applied)


def test_preprocessing_config_defaults_match_legacy() -> None:
    """Default PreprocessingConfig should reproduce legacy flat_field+denoise+CLAHE behaviour."""
    img = _make_gradient_image()
    result_default = auto_correct_microscope_image(img)
    result_explicit = auto_correct_microscope_image(img, preprocessing=PreprocessingConfig())
    np.testing.assert_array_equal(result_default.image, result_explicit.image)


# ---------------------------------------------------------------------------
# _parse_preprocessing_config
# ---------------------------------------------------------------------------


def test_parse_preprocessing_config_defaults() -> None:
    """Empty dict should produce default PreprocessingConfig."""
    cfg = _parse_preprocessing_config({})
    assert cfg == PreprocessingConfig()


def test_parse_preprocessing_config_invalid_stripe_axis() -> None:
    with pytest.raises(ValueError, match="stripe_axis"):
        _parse_preprocessing_config({"stripe_axis": "diagonal"})


def test_parse_preprocessing_config_invalid_denoise_method() -> None:
    with pytest.raises(ValueError, match="denoising_method"):
        _parse_preprocessing_config({"denoising_method": "fft"})


def test_parse_preprocessing_config_invalid_ksize() -> None:
    with pytest.raises(ValueError, match="denoise_ksize"):
        _parse_preprocessing_config({"denoise_ksize": 4})  # even → invalid
