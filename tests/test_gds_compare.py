"""Tests for GDS-vs-GDS comparison and bias recovery."""

from __future__ import annotations

from pathlib import Path

import gdstk
import numpy as np
from shapely.geometry import box

from optgdsmet.metrology.gds_compare import compare_gds_files
from optgdsmet.metrology.metrics import compute_metrics


def _write_single_polygon_gds(path: Path, points: np.ndarray, layer: int = 1) -> None:
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell("TOP")
    cell.add(gdstk.Polygon(points, layer=layer, datatype=0))
    lib.write_gds(path)


def test_gds_compare_recovers_buffer_bias_within_step(tmp_path: Path) -> None:
    """Bias sweep should recover known dilation within one step."""
    design_poly = np.array(
        [
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 8.0],
            [0.0, 8.0],
        ],
        dtype=np.float64,
    )

    true_bias = 0.30
    buffered = box(0.0, 0.0, 10.0, 8.0).buffer(true_bias, join_style=2)
    printed_poly = np.array(buffered.exterior.coords[:-1], dtype=np.float64)

    gds_a = tmp_path / "design.gds"
    gds_b = tmp_path / "printed.gds"
    _write_single_polygon_gds(gds_a, design_poly)
    _write_single_polygon_gds(gds_b, printed_poly)

    out_dir = tmp_path / "compare"
    step = 0.02
    result = compare_gds_files(
        gds_a=gds_a,
        gds_b=gds_b,
        out_dir=out_dir,
        bias_min_um=-1.0,
        bias_max_um=1.0,
        bias_step_um=step,
    )

    assert abs(result.best_fit_bias_um - true_bias) <= step + 1e-9
    assert (out_dir / "metrics.csv").exists()
    assert (out_dir / "metrics.csv.meta.json").exists()
    assert (out_dir / "compare_metrics.csv").exists()
    assert (out_dir / "compare_metrics.csv.meta.json").exists()
    assert (out_dir / "bias_sweep.csv").exists()
    assert (out_dir / "bias_sweep.csv.meta.json").exists()
    assert (out_dir / "corner_tip_metrics.csv").exists()
    assert (out_dir / "corner_tip_metrics.csv.meta.json").exists()
    assert (out_dir / "corner_tip_debug.png").exists()
    assert (out_dir / "defect_report.csv").exists()
    assert (out_dir / "defect_report.csv.meta.json").exists()
    assert (out_dir / "defect_debug.png").exists()
    assert (out_dir / "xor_result.gds").exists()
    assert (out_dir / "xor_vs_bias.png").exists()
    assert 0.0 <= result.iou <= 1.0
    assert 0.0 <= result.dice <= 1.0
    assert np.isfinite(result.corner_rounding_proxy_mean_um)

    design_mask = np.zeros((80, 100), dtype=np.uint8)
    design_mask[10:70, 10:90] = 255
    metrics = compute_metrics(
        warped_image=design_mask,
        design_mask=design_mask,
        pixel_size_um=0.1,
        bbox_um=(0.0, 0.0, 10.0, 8.0),
        gds_compare_result=result,
    )
    assert metrics.corner_rounding_proxy_mean_um == result.corner_rounding_proxy_mean_um
    assert metrics.corner_rounding_proxy_nm == result.corner_rounding_proxy_mean_um * 1000.0
