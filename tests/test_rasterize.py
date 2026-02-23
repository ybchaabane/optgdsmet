"""Tests for polygon rasterization helpers."""

from __future__ import annotations

import numpy as np

from optgdsmet.gds.rasterize import (
    compute_bbox_from_polygons,
    rasterize_polygons,
)


def test_rasterized_area_is_within_tolerance() -> None:
    """Raster area should be close to analytic polygon area."""
    polygon = np.array(
        [
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 5.0],
            [0.0, 5.0],
        ],
        dtype=np.float64,
    )
    polygons = [polygon]

    pixel_size_um = 0.1
    bbox_um = compute_bbox_from_polygons(polygons)
    result = rasterize_polygons(polygons, pixel_size_um=pixel_size_um, bbox_um=bbox_um)

    raster_area_um2 = float(result.mask.sum()) * (pixel_size_um**2)
    expected_area_um2 = 50.0

    rel_error = abs(raster_area_um2 - expected_area_um2) / expected_area_um2
    assert rel_error < 0.05
