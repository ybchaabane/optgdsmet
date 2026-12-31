"""Tests for config loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from optgdsmet.config import PipelineConfig, load_config


def test_load_config_returns_pipeline_config() -> None:
    """Loader should parse the example config into a dataclass instance."""
    cfg = load_config(Path("examples/synthetic/config.yaml"))
    assert isinstance(cfg, PipelineConfig)
    assert cfg.pixel_size_nm_per_px == 76.949
    assert cfg.fiducial_spec.expected_size_px == 103.97
    assert cfg.fiducial_spec.expected_count == 3
    assert cfg.fiducial_spec.corner_mode == "tl_bl_br"


def test_load_config_missing_key_raises_helpful_value_error(tmp_path: Path) -> None:
    """Missing required keys should raise ValueError with clear field path."""
    bad_config = tmp_path / "bad_config.yaml"
    bad_config.write_text(
        """
fiducial_spec:
  expected_size_px: 18.0
  search_radius_px: 40.0
  min_contrast: 0.15
thresholds:
  binarization: 0.5
  xor_bias_step_nm: 2.0
  corner_window_px: 7.0
""".strip()
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Missing required config field: config.pixel_size_nm_per_px"):
        load_config(bad_config)
