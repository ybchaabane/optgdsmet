"""Tests for fab-rule thickness, gap, radius, and area measurements."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from optgdsmet.metrology.fab_rules import measure_fab_rules, write_fab_rule_outputs
from optgdsmet.metrology.metrics import compute_metrics


def _bar_mask(width: int = 80, height: int = 40, bar_width: int = 12) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    x0 = (width - bar_width) // 2
    mask[6 : height - 6, x0 : x0 + bar_width] = 255
    return mask


def _gap_mask() -> np.ndarray:
    mask = np.zeros((48, 80), dtype=np.uint8)
    mask[8:40, 10:26] = 255
    mask[8:40, 34:50] = 255
    return mask


def test_bar_thickness_matches_drawn_width() -> None:
    pixel_size_um = 0.025
    mask = _bar_mask(bar_width=12)
    result = measure_fab_rules(mask, pixel_size_um, (0.0, 0.0, 2.0, 1.0))
    expected = 12 * pixel_size_um
    assert abs(result.design.min_thickness_um - expected) <= pixel_size_um


def test_gap_matches_drawn_spacing() -> None:
    pixel_size_um = 0.025
    mask = _gap_mask()
    result = measure_fab_rules(mask, pixel_size_um, (0.0, 0.0, 2.0, 1.2))
    expected = 8 * pixel_size_um
    assert abs(result.design.min_gap_um - expected) <= pixel_size_um


def test_circle_radius_is_near_drawn_radius() -> None:
    pixel_size_um = 0.025
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask, (100, 100), 40, 255, -1)
    result = measure_fab_rules(mask, pixel_size_um, (0.0, 0.0, 5.0, 5.0))
    expected = 40 * pixel_size_um
    assert abs(result.design.min_radius_um - expected) <= 0.20


def test_local_thickness_map_fills_bar_width() -> None:
    pixel_size_um = 0.025
    mask = _bar_mask(bar_width=12)
    result = measure_fab_rules(mask, pixel_size_um, (0.0, 0.0, 2.0, 1.0))
    thickness_map = result.design.thickness_map_um
    assert thickness_map is not None
    row = thickness_map[thickness_map.shape[0] // 2]
    filled = row[np.isfinite(row)]
    assert filled.size > 0
    assert abs(float(np.median(filled)) - 12 * pixel_size_um) <= 2 * pixel_size_um


def test_exclusion_mask_drops_thin_fiducial_from_min_thickness() -> None:
    pixel_size_um = 0.025
    mask = _bar_mask(width=80, height=40, bar_width=12)
    mask[2:6, 2:20] = 255
    exclusion = np.zeros(mask.shape, dtype=np.uint8)
    exclusion[0:8, 0:22] = 1
    full = measure_fab_rules(mask, pixel_size_um, (0.0, 0.0, 2.0, 1.0))
    cropped = measure_fab_rules(
        mask,
        pixel_size_um,
        (0.0, 0.0, 2.0, 1.0),
        exclusion_mask=exclusion,
    )
    assert full.design.min_thickness_um < cropped.design.min_thickness_um
    assert abs(cropped.design.min_thickness_um - 12 * pixel_size_um) <= pixel_size_um


def test_print_deltas_and_outputs(tmp_path: Path) -> None:
    pixel_size_um = 0.025
    design = _bar_mask(bar_width=12)
    printed = _bar_mask(bar_width=10)
    result = measure_fab_rules(
        design,
        pixel_size_um,
        (0.0, 0.0, 2.0, 1.0),
        printed_mask=printed,
    )
    assert result.printed is not None
    assert result.printed.min_thickness_um < result.design.min_thickness_um
    paths = write_fab_rule_outputs(result, tmp_path / "fab_rules", (0.0, 0.0, 2.0, 1.0))
    assert paths["summary"].exists()
    assert paths["samples"].exists()
    assert (tmp_path / "fab_rules" / "thickness_hist.png").exists()

    metrics = compute_metrics(
        warped_image=design,
        design_mask=design,
        pixel_size_um=pixel_size_um,
        bbox_um=(0.0, 0.0, 2.0, 1.0),
        printed_mask=printed,
        fab_rules=result,
    )
    assert metrics.design_min_thickness_um == result.design.min_thickness_um
    assert metrics.print_min_thickness_um == result.printed.min_thickness_um
    assert metrics.min_thickness_delta_um < 0.0
