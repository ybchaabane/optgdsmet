"""Tests for local uniformity map utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from optgdsmet.metrology.local_maps import write_local_map_from_points, write_local_map_from_raster


def test_write_local_map_from_points(tmp_path: Path) -> None:
    bbox = (0.0, 0.0, 20.0, 20.0)
    points = np.asarray(
        [
            [2.0, 2.0],
            [3.0, 3.0],
            [12.0, 12.0],
            [13.0, 13.0],
        ],
        dtype=np.float64,
    )
    values = np.asarray([1.0, 3.0, 10.0, 14.0], dtype=np.float64)
    out_csv = tmp_path / "local_cd.csv"
    out_png = tmp_path / "local_cd.png"

    result = write_local_map_from_points(
        points_um=points,
        values=values,
        bbox_um=bbox,
        tile_um=10.0,
        out_csv=out_csv,
        out_png=out_png,
        metric_name="cd_bias_um",
        title="CD",
    )

    assert result.csv_path.exists()
    assert result.csv_path.with_suffix(".csv.meta.json").exists()
    assert result.png_path.exists()
    assert result.values.shape == (2, 2)
    assert np.isfinite(result.values).sum() >= 2


def test_write_local_map_from_raster(tmp_path: Path) -> None:
    bbox = (0.0, 0.0, 20.0, 20.0)
    raster = np.zeros((20, 20), dtype=np.float64)
    mask = np.zeros((20, 20), dtype=np.uint8)
    raster[2:6, 2:6] = 0.2
    mask[2:6, 2:6] = 255
    raster[12:16, 12:16] = -0.4
    mask[12:16, 12:16] = 255

    out_csv = tmp_path / "local_edge.csv"
    out_png = tmp_path / "local_edge.png"
    result = write_local_map_from_raster(
        raster_values=raster,
        valid_mask=mask,
        bbox_um=bbox,
        tile_um=10.0,
        out_csv=out_csv,
        out_png=out_png,
        metric_name="edge_bias_um",
        title="Edge",
    )

    assert result.csv_path.exists()
    assert result.csv_path.with_suffix(".csv.meta.json").exists()
    assert result.png_path.exists()
    assert result.values.shape == (2, 2)
    assert np.isfinite(result.values).sum() >= 2
