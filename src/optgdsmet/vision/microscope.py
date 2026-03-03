"""Microscope image loading and preprocessing helpers."""

from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from optgdsmet.config import PreprocessingConfig


def load_microscope_image(path: Path) -> np.ndarray:
    """Load a microscope image into a NumPy uint8 array.

    Supported formats: 8-bit grayscale, 8-bit BGR/BGRA PNG or TIFF.

    16-bit images are automatically downscaled to 8-bit using a 1%–99%
    percentile intensity stretch so that bright or dark outlier pixels do not
    clip the useful dynamic range.  A :class:`UserWarning` is issued whenever
    this automatic conversion is applied.
    """
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Failed to read microscope image: {path}")

    if image.dtype == np.uint16:
        warnings.warn(
            f"16-bit image detected at '{path}'; downscaling to 8-bit via "
            "1%–99% percentile stretch.  Supply an 8-bit image to bypass this "
            "conversion.",
            stacklevel=2,
        )
        lo = float(np.percentile(image, 1))
        hi = float(np.percentile(image, 99))
        scale = max(hi - lo, 1.0)
        image = np.clip((image.astype(np.float32) - lo) / scale * 255.0, 0, 255).astype(np.uint8)

    return image


@dataclass(frozen=True)
class ImageCorrectionResult:
    """Result of deterministic microscope image auto-correction."""

    image: np.ndarray
    metadata: dict[str, object]
    steps_applied: tuple[str, ...] = field(default_factory=tuple)


def _to_gray_u8(image: np.ndarray) -> np.ndarray:
    """Convert any supported image array to uint8 grayscale."""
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


# ---------------------------------------------------------------------------
# Preprocessing sub-steps
# ---------------------------------------------------------------------------


def _correct_hot_pixels(img: np.ndarray, threshold_sigma: float = 7.0) -> tuple[np.ndarray, int]:
    """Replace hot/dead pixels with the local 3×3 median value.

    A pixel is considered a hot/dead pixel if its absolute deviation from the
    local median exceeds ``threshold_sigma`` times the global image standard
    deviation.

    Returns the corrected image and the count of replaced pixels.
    """
    local_median = cv2.medianBlur(img, 3)
    global_std = float(np.std(img))
    diff = np.abs(img.astype(np.int32) - local_median.astype(np.int32))
    mask = diff > threshold_sigma * max(global_std, 1.0)
    corrected = img.copy()
    corrected[mask] = local_median[mask]
    return corrected, int(np.count_nonzero(mask))


def _remove_scan_stripes(img: np.ndarray, axis: str = "row") -> np.ndarray:
    """Subtract per-row or per-column mean profile to suppress raster banding.

    The global mean is added back after subtraction to preserve the overall
    dynamic range.  Supported *axis* values: ``"row"``, ``"col"``, ``"both"``.
    """
    img_f = img.astype(np.float32)
    global_mean = float(np.mean(img_f))

    def _subtract_axis(arr: np.ndarray, along_rows: bool) -> np.ndarray:
        if along_rows:
            profile = arr.mean(axis=1, keepdims=True)  # shape (H, 1)
        else:
            profile = arr.mean(axis=0, keepdims=True)  # shape (1, W)
        return arr - profile + global_mean

    if axis in ("row", "both"):
        img_f = _subtract_axis(img_f, along_rows=True)
    if axis in ("col", "both"):
        img_f = _subtract_axis(img_f, along_rows=False)

    return np.clip(img_f, 0, 255).astype(np.uint8)


def _correct_flat_field_gaussian(img: np.ndarray, sigma_px: float = 0.0) -> np.ndarray:
    """Subtract a Gaussian-blurred background to remove slow illumination gradients."""
    img_f = img.astype(np.float32)
    h, w = img.shape
    if sigma_px <= 0.0:
        sigma_px = max(8.0, 0.08 * min(float(h), float(w)))
    background = cv2.GaussianBlur(img_f, (0, 0), sigmaX=sigma_px, sigmaY=sigma_px)
    corrected = img_f - background + float(np.mean(background))
    return np.clip(corrected, 0, 255).astype(np.uint8)


def _correct_flat_field_tophat(img: np.ndarray, radius_px: int = 64) -> np.ndarray:
    """Morphological white top-hat to flatten non-uniform illumination.

    Unlike the Gaussian approach this is model-free: it makes no assumption
    about the shape of the illumination gradient and handles off-centre
    vignetting without parameter tuning.
    """
    radius_px = max(1, int(radius_px))
    d = 2 * radius_px + 1
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
    img_f = img.astype(np.float32)
    # morphological opening estimates the slowly-varying background
    background = cv2.morphologyEx(img_f, cv2.MORPH_OPEN, se)
    corrected = img_f - background + float(np.mean(background))
    return np.clip(corrected, 0, 255).astype(np.uint8)


def _denoise(
    img: np.ndarray,
    method: str = "median",
    *,
    ksize: int = 3,
    bilateral_d: int = 9,
    bilateral_sigma_color: float = 75.0,
    bilateral_sigma_space: float = 75.0,
    nlm_h: float = 10.0,
) -> np.ndarray:
    """Apply a spatial denoising filter.

    *method* choices:
    - ``"median"``: fast, removes salt-and-pepper noise, mildly blurs edges.
    - ``"bilateral"``: edge-preserving, better for feature-edge metrology.
    - ``"nlm"``: non-local means, strongest noise reduction with edge
      preservation; slower.
    """
    if method == "median":
        ksize = max(3, ksize) if ksize % 2 == 1 else ksize + 1
        return cv2.medianBlur(img, ksize)
    if method == "bilateral":
        return cv2.bilateralFilter(img, bilateral_d, bilateral_sigma_color, bilateral_sigma_space)
    if method == "nlm":
        return cv2.fastNlMeansDenoising(img, h=nlm_h)
    raise ValueError(
        f"Unknown denoising method: {method!r}. Choose 'median', 'bilateral', or 'nlm'."
    )


# ---------------------------------------------------------------------------
# Main preprocessing entry point
# ---------------------------------------------------------------------------


def auto_correct_microscope_image(
    image: np.ndarray,
    preprocessing: PreprocessingConfig | None = None,
) -> ImageCorrectionResult:
    """Apply deterministic preprocessing for robust fiducial detection and registration.

    Processing order (each step is individually gated by the corresponding
    ``enable_*`` flag in *preprocessing*):

    1. Convert to uint8 grayscale
    2. Hot-pixel / dead-pixel correction
    3. Scan-stripe removal
    4. Flat-field / vignetting correction (Gaussian or top-hat)
    5. Global contrast normalisation to [0, 255]
    6. Spatial denoising (median / bilateral / NLM)
    7. CLAHE local contrast enhancement

    When *preprocessing* is ``None`` the defaults of
    :class:`~optgdsmet.config.PreprocessingConfig` are used, which reproduce
    the legacy behaviour (Gaussian flat-field + median blur + CLAHE).
    """
    # Late import to avoid circular dependency; PreprocessingConfig is a pure
    # dataclass with no heavy dependencies.
    if preprocessing is None:
        from optgdsmet.config import PreprocessingConfig

        preprocessing = PreprocessingConfig()

    gray = _to_gray_u8(image)
    out = gray.copy()
    steps: list[str] = []
    metadata: dict[str, object] = {
        "input_mean": float(np.mean(gray)),
        "input_std": float(np.std(gray)),
    }

    # --- 1. Hot-pixel correction ---
    if preprocessing.enable_hot_pixel_correction:
        out, hot_pixel_count = _correct_hot_pixels(out, preprocessing.hot_pixel_threshold_sigma)
        metadata["hot_pixel_threshold_sigma"] = preprocessing.hot_pixel_threshold_sigma
        metadata["hot_pixel_count"] = hot_pixel_count
        steps.append("hot_pixel_correction")

    # --- 2. Scan-stripe removal ---
    if preprocessing.enable_stripe_removal:
        out = _remove_scan_stripes(out, axis=preprocessing.stripe_axis)
        metadata["stripe_axis"] = preprocessing.stripe_axis
        steps.append("stripe_removal")

    # --- 3. Flat-field / vignetting correction ---
    if preprocessing.enable_flat_field:
        if preprocessing.flat_field_method == "tophat":
            out = _correct_flat_field_tophat(out, radius_px=preprocessing.tophat_radius_px)
            metadata["flat_field_method"] = "tophat"
            metadata["tophat_radius_px"] = preprocessing.tophat_radius_px
        else:
            h, w = out.shape
            sigma = (
                preprocessing.flat_field_sigma_px
                if preprocessing.flat_field_sigma_px > 0.0
                else max(8.0, 0.08 * min(float(h), float(w)))
            )
            out = _correct_flat_field_gaussian(out, sigma_px=sigma)
            metadata["flat_field_method"] = "gaussian"
            metadata["flat_field_sigma_px"] = sigma
        steps.append("flat_field")

    # --- 4. Global normalisation ---
    out_f = cv2.normalize(out.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX)
    out = np.clip(out_f, 0, 255).astype(np.uint8)

    # --- 5. Denoising ---
    if preprocessing.enable_denoising:
        out = _denoise(
            out,
            method=preprocessing.denoising_method,
            ksize=preprocessing.denoise_ksize,
            bilateral_d=preprocessing.bilateral_d,
            bilateral_sigma_color=preprocessing.bilateral_sigma_color,
            bilateral_sigma_space=preprocessing.bilateral_sigma_space,
            nlm_h=preprocessing.nlm_h,
        )
        metadata["denoising_method"] = preprocessing.denoising_method
        steps.append("denoising")

    # --- 6. CLAHE ---
    if preprocessing.enable_clahe:
        tile = preprocessing.clahe_tile_grid_size
        clahe = cv2.createCLAHE(
            clipLimit=preprocessing.clahe_clip_limit,
            tileGridSize=(tile, tile),
        )
        out = clahe.apply(out)
        metadata["clahe_clip_limit"] = preprocessing.clahe_clip_limit
        metadata["clahe_tile_grid_size"] = tile
        steps.append("clahe")

    metadata["output_mean"] = float(np.mean(out))
    metadata["output_std"] = float(np.std(out))
    return ImageCorrectionResult(image=out, metadata=metadata, steps_applied=tuple(steps))
