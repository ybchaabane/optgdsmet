"""Typed pipeline configuration and loader utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration for the microscope image preprocessing step.

    All fields are optional with defaults that match the legacy behaviour when
    ``--auto-correct-image`` is used without a ``preprocessing`` YAML block.
    """

    # ---- Hot-pixel / dead-pixel correction ---------------------------------
    enable_hot_pixel_correction: bool = False
    """Replace pixels that deviate from their local neighbourhood by more than
    ``hot_pixel_threshold_sigma`` × global standard deviation."""
    hot_pixel_threshold_sigma: float = 7.0

    # ---- Scan-stripe / raster-banding removal --------------------------------
    enable_stripe_removal: bool = False
    """Subtract per-row (or per-column) mean profile to suppress SEM raster
    banding.  The global mean is added back to preserve dynamic range."""
    stripe_axis: str = "row"
    """Which axis to remove stripes along: ``"row"``, ``"col"``, or ``"both"``."""

    # ---- Vignetting / flat-field correction ---------------------------------
    enable_flat_field: bool = True
    """Subtract a slowly-varying background to flatten uneven illumination."""
    flat_field_method: str = "gaussian"
    """Background estimation method: ``"gaussian"`` (large-sigma Gaussian blur)
    or ``"tophat"`` (morphological white top-hat, model-free)."""
    flat_field_sigma_px: float = 0.0
    """Gaussian sigma for flat-field subtraction in pixels.  Zero means
    auto-compute as ``max(8, 0.08 × min(H, W))``."""
    tophat_radius_px: int = 64
    """Radius of the disk structuring element used by the top-hat method."""

    # ---- Denoising ----------------------------------------------------------
    enable_denoising: bool = True
    """Apply a spatial denoising filter after background correction."""
    denoising_method: str = "median"
    """Denoising algorithm: ``"median"``, ``"bilateral"``, or ``"nlm"``
    (non-local means).  *bilateral* and *nlm* are edge-preserving and
    preferred for CD/edge metrology."""
    denoise_ksize: int = 3
    """Kernel size for median blur (must be odd ≥ 3)."""
    bilateral_d: int = 9
    """Neighbourhood diameter for bilateral filter."""
    bilateral_sigma_color: float = 75.0
    """Bilateral filter colour-space sigma."""
    bilateral_sigma_space: float = 75.0
    """Bilateral filter coordinate-space sigma."""
    nlm_h: float = 10.0
    """Non-local means filter strength (``h`` parameter)."""

    # ---- CLAHE --------------------------------------------------------------
    enable_clahe: bool = True
    """Apply CLAHE (contrast-limited adaptive histogram equalization) as the
    final step to boost local contrast."""
    clahe_clip_limit: float = 2.0
    """CLAHE clip limit; higher values give stronger contrast enhancement."""
    clahe_tile_grid_size: int = 8
    """CLAHE tile grid size (tiles per axis)."""


@dataclass(frozen=True)
class FiducialSpec:
    """Expected fiducial properties used during registration."""

    expected_size_px: float
    search_radius_px: float
    min_contrast: float
    min_score: float = 0.55
    max_detections: int = 64
    expected_count: int = 0
    corner_mode: str = "none"
    exclude_bottom_frac: float = 0.0


@dataclass(frozen=True)
class RegistrationResult:
    """Registration quality summary for one alignment."""

    transform_matrix: tuple[tuple[float, ...], ...]
    rms_error_px: float
    inlier_count: int


@dataclass(frozen=True)
class MetricsResult:
    """Metrology summary values for one run."""

    cd_bias_nm: float
    gap_bias_nm: float
    corner_rounding_proxy_nm: float
    global_best_fit_bias_nm: float


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level pipeline configuration values."""

    pixel_size_nm_per_px: float
    fiducial_spec: FiducialSpec
    thresholds: dict[str, float]
    ransac_threshold_um: float = 0.5
    """Reprojection threshold for RANSAC affine fitting (µm).  Used when
    more than 3 fiducials are available; ignored for the 3-point exact solve."""
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    """Microscope image preprocessing settings.  Consumed when
    ``--auto-correct-image`` is active."""


def _require_key(mapping: dict[str, Any], key: str, context: str) -> Any:
    """Return required key value or raise a clear ValueError."""
    if key not in mapping:
        raise ValueError(f"Missing required config field: {context}.{key}")
    return mapping[key]


def _require_float(mapping: dict[str, Any], key: str, context: str) -> float:
    """Read a numeric value as float with explicit error text."""
    value = _require_key(mapping, key, context)
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Config field must be numeric: {context}.{key}") from exc


def _optional_float(mapping: dict[str, Any], key: str, default: float, context: str) -> float:
    """Read optional float value with clear validation text."""
    if key not in mapping:
        return float(default)
    value = mapping[key]
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Config field must be numeric: {context}.{key}") from exc


def _optional_int(mapping: dict[str, Any], key: str, default: int, context: str) -> int:
    """Read optional int value with clear validation text."""
    if key not in mapping:
        return int(default)
    value = mapping[key]
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Config field must be integer: {context}.{key}") from exc


def _optional_str(mapping: dict[str, Any], key: str, default: str) -> str:
    """Read optional string value."""
    if key not in mapping:
        return default
    return str(mapping[key])


def load_config(path: str | Path) -> PipelineConfig:
    """Load and validate a pipeline YAML config file."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping with required fields.")

    pixel_size_nm_per_px = _require_float(raw, "pixel_size_nm_per_px", "config")

    fiducial_raw = _require_key(raw, "fiducial_spec", "config")
    if not isinstance(fiducial_raw, dict):
        raise ValueError("Config field must be a mapping: config.fiducial_spec")

    fiducial_spec = FiducialSpec(
        expected_size_px=_require_float(fiducial_raw, "expected_size_px", "config.fiducial_spec"),
        search_radius_px=_require_float(fiducial_raw, "search_radius_px", "config.fiducial_spec"),
        min_contrast=_require_float(fiducial_raw, "min_contrast", "config.fiducial_spec"),
        min_score=_optional_float(fiducial_raw, "min_score", 0.55, "config.fiducial_spec"),
        max_detections=_optional_int(fiducial_raw, "max_detections", 64, "config.fiducial_spec"),
        expected_count=_optional_int(fiducial_raw, "expected_count", 0, "config.fiducial_spec"),
        corner_mode=_optional_str(fiducial_raw, "corner_mode", "none"),
        exclude_bottom_frac=_optional_float(
            fiducial_raw, "exclude_bottom_frac", 0.0, "config.fiducial_spec"
        ),
    )
    if fiducial_spec.corner_mode not in {"none", "tl_bl_br"}:
        raise ValueError(
            "Config field must be one of {'none', 'tl_bl_br'}: config.fiducial_spec.corner_mode"
        )
    if fiducial_spec.expected_count < 0:
        raise ValueError("Config field must be >= 0: config.fiducial_spec.expected_count")
    if fiducial_spec.max_detections <= 0:
        raise ValueError("Config field must be > 0: config.fiducial_spec.max_detections")
    if not (0.0 <= fiducial_spec.exclude_bottom_frac < 1.0):
        raise ValueError("Config field must be in [0, 1): config.fiducial_spec.exclude_bottom_frac")

    thresholds_raw = _require_key(raw, "thresholds", "config")
    if not isinstance(thresholds_raw, dict):
        raise ValueError("Config field must be a mapping: config.thresholds")

    thresholds: dict[str, float] = {}
    required_thresholds = ("binarization", "xor_bias_step_nm", "corner_window_px")
    for threshold_key in required_thresholds:
        thresholds[threshold_key] = _require_float(
            thresholds_raw, threshold_key, "config.thresholds"
        )

    preprocessing = _parse_preprocessing_config(raw.get("preprocessing") or {})

    return PipelineConfig(
        pixel_size_nm_per_px=pixel_size_nm_per_px,
        fiducial_spec=fiducial_spec,
        thresholds=thresholds,
        ransac_threshold_um=_optional_float(raw, "ransac_threshold_um", 0.5, "config"),
        preprocessing=preprocessing,
    )


def _parse_preprocessing_config(raw: dict[str, Any]) -> PreprocessingConfig:
    """Parse an optional ``preprocessing`` YAML block into a :class:`PreprocessingConfig`."""
    ctx = "config.preprocessing"
    _VALID_STRIPE_AXES = {"row", "col", "both"}
    _VALID_FF_METHODS = {"gaussian", "tophat"}
    _VALID_DENOISE_METHODS = {"median", "bilateral", "nlm"}

    def _opt_bool(key: str, default: bool) -> bool:
        if key not in raw:
            return default
        val = raw[key]
        if not isinstance(val, bool):
            raise ValueError(f"Config field must be a boolean: {ctx}.{key}")
        return val

    stripe_axis = _optional_str(raw, "stripe_axis", "row")
    if stripe_axis not in _VALID_STRIPE_AXES:
        raise ValueError(f"Config field must be one of {_VALID_STRIPE_AXES}: {ctx}.stripe_axis")

    ff_method = _optional_str(raw, "flat_field_method", "gaussian")
    if ff_method not in _VALID_FF_METHODS:
        raise ValueError(
            f"Config field must be one of {_VALID_FF_METHODS}: {ctx}.flat_field_method"
        )

    denoise_method = _optional_str(raw, "denoising_method", "median")
    if denoise_method not in _VALID_DENOISE_METHODS:
        raise ValueError(
            f"Config field must be one of {_VALID_DENOISE_METHODS}: {ctx}.denoising_method"
        )

    denoise_ksize = _optional_int(raw, "denoise_ksize", 3, ctx)
    if denoise_ksize < 3 or denoise_ksize % 2 == 0:
        raise ValueError(f"Config field must be an odd integer >= 3: {ctx}.denoise_ksize")

    tophat_radius = _optional_int(raw, "tophat_radius_px", 64, ctx)
    if tophat_radius < 1:
        raise ValueError(f"Config field must be >= 1: {ctx}.tophat_radius_px")

    clahe_tile = _optional_int(raw, "clahe_tile_grid_size", 8, ctx)
    if clahe_tile < 1:
        raise ValueError(f"Config field must be >= 1: {ctx}.clahe_tile_grid_size")

    return PreprocessingConfig(
        enable_hot_pixel_correction=_opt_bool("enable_hot_pixel_correction", False),
        hot_pixel_threshold_sigma=_optional_float(raw, "hot_pixel_threshold_sigma", 7.0, ctx),
        enable_stripe_removal=_opt_bool("enable_stripe_removal", False),
        stripe_axis=stripe_axis,
        enable_flat_field=_opt_bool("enable_flat_field", True),
        flat_field_method=ff_method,
        flat_field_sigma_px=_optional_float(raw, "flat_field_sigma_px", 0.0, ctx),
        tophat_radius_px=tophat_radius,
        enable_denoising=_opt_bool("enable_denoising", True),
        denoising_method=denoise_method,
        denoise_ksize=denoise_ksize,
        bilateral_d=_optional_int(raw, "bilateral_d", 9, ctx),
        bilateral_sigma_color=_optional_float(raw, "bilateral_sigma_color", 75.0, ctx),
        bilateral_sigma_space=_optional_float(raw, "bilateral_sigma_space", 75.0, ctx),
        nlm_h=_optional_float(raw, "nlm_h", 10.0, ctx),
        enable_clahe=_opt_bool("enable_clahe", True),
        clahe_clip_limit=_optional_float(raw, "clahe_clip_limit", 2.0, ctx),
        clahe_tile_grid_size=clahe_tile,
    )
