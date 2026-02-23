"""Tests for printed mask extraction and polygonization."""

from __future__ import annotations

from pathlib import Path

import cv2
import gdstk
import numpy as np

from optgdsmet.metrology.printed import (
    RasterFrame,
    extract_printed_mask,
    mask_to_polygons_um,
    write_polygons_to_gds,
)


def _polygon_area_um2(points: np.ndarray) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def test_synthetic_segment_polygonize_area_match(tmp_path: Path) -> None:
    """Segmented-polygonized area should match synthetic ground truth within tolerance."""
    h, w = 220, 260
    truth_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(truth_mask, (30, 40), (110, 170), 255, thickness=-1)
    cv2.circle(truth_mask, (180, 120), 36, 255, thickness=-1)

    rng = np.random.default_rng(7)
    background = np.full((h, w), 210, dtype=np.float32)
    gradient = np.linspace(0, 20, w, dtype=np.float32)[None, :]
    image = background + gradient
    image[truth_mask > 0] -= 120.0
    image += rng.normal(0.0, 4.0, size=image.shape).astype(np.float32)
    image = np.clip(image, 0, 255).astype(np.uint8)

    segmented = extract_printed_mask(
        image,
        design_prior_mask=None,
        adaptive_block_size=35,
        adaptive_c=5.0,
        min_component_area_px=40,
    )

    frame = RasterFrame(bbox_um=(0.0, 0.0, w * 0.2, h * 0.2), pixel_size_um=0.2)
    polygons = mask_to_polygons_um(
        segmented,
        frame=frame,
        min_area_px=40.0,
        simplify_tolerance_px=0.002,
    )

    assert len(polygons) >= 2

    truth_area_um2 = float(np.sum(truth_mask > 0)) * (frame.pixel_size_um**2)
    poly_area_um2 = float(sum(_polygon_area_um2(poly) for poly in polygons))
    rel_error = abs(poly_area_um2 - truth_area_um2) / max(truth_area_um2, 1e-9)
    assert rel_error < 0.15

    out_gds = tmp_path / "printed_from_image.gds"
    write_polygons_to_gds(polygons, out_gds, layer=101)
    assert out_gds.exists()

    lib = gdstk.read_gds(out_gds)
    top = lib.top_level()
    assert top
    assert len(top[0].get_polygons()) >= 1
