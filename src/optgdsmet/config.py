"""Typed pipeline configuration and loader utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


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

    return PipelineConfig(
        pixel_size_nm_per_px=pixel_size_nm_per_px,
        fiducial_spec=fiducial_spec,
        thresholds=thresholds,
        ransac_threshold_um=_optional_float(raw, "ransac_threshold_um", 0.5, "config"),
    )
