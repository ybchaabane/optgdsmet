"""Tests for design-guided edge CD metrology."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import gdstk
import numpy as np

from optgdsmet.metrology.edge_cd import run_measure_cd_cli


def _um_to_px_point(x_um: float, y_um: float, bbox_um: tuple[float, float, float, float], pixel_size_um: float) -> tuple[int, int]:
    xmin, _, _, ymax = bbox_um
    c = int(round((x_um - xmin) / pixel_size_um - 0.5))
    r = int(round((ymax - y_um) / pixel_size_um - 0.5))
    return c, r


def test_blurred_rectangle_width_recovery(tmp_path: Path) -> None:
    """Width measurement on blurred synthetic rectangle should be within tolerance."""
    bbox_um = (0.0, 0.0, 40.0, 30.0)
    pixel_size_um = 0.1
    width_px = int(round((bbox_um[2] - bbox_um[0]) / pixel_size_um))
    height_px = int(round((bbox_um[3] - bbox_um[1]) / pixel_size_um))

    image = np.full((height_px, width_px), 220, dtype=np.uint8)
    rect_x0, rect_x1 = 10.0, 30.0
    rect_y0, rect_y1 = 13.0, 17.0  # design width 4.0 um

    p0 = _um_to_px_point(rect_x0, rect_y1, bbox_um, pixel_size_um)
    p1 = _um_to_px_point(rect_x1, rect_y0, bbox_um, pixel_size_um)
    cv2.rectangle(image, p0, p1, color=40, thickness=-1)
    image = cv2.GaussianBlur(image, (0, 0), sigmaX=1.2, sigmaY=1.2)

    warped_path = tmp_path / "warped.png"
    assert cv2.imwrite(str(warped_path), image)

    gds_path = tmp_path / "design.gds"
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell("TOP")
    rect_poly = np.array(
        [[rect_x0, rect_y0], [rect_x1, rect_y0], [rect_x1, rect_y1], [rect_x0, rect_y1]],
        dtype=np.float64,
    )
    cell.add(gdstk.Polygon(rect_poly, layer=1, datatype=0))
    lib.write_gds(gds_path)

    transform_json = tmp_path / "transform.json"
    transform_json.write_text(
        json.dumps(
            {
                "transform_px_to_um": [[pixel_size_um, 0.0, bbox_um[0]], [0.0, -pixel_size_um, bbox_um[3]], [0.0, 0.0, 1.0]],
                "pixel_size_um": pixel_size_um,
                "bbox_um": {"xmin": bbox_um[0], "ymin": bbox_um[1], "xmax": bbox_um[2], "ymax": bbox_um[3]},
            }
        ),
        encoding="utf-8",
    )

    out_csv = tmp_path / "cd_metrics.csv"
    out_dbg = tmp_path / "cd_debug.png"

    csv_path, dbg_path, features, _ = run_measure_cd_cli(
        warped_image_path=warped_path,
        gds_path=gds_path,
        layer=1,
        datatype=0,
        out_csv_path=out_csv,
        debug_path=out_dbg,
        transform_json_path=transform_json,
    )

    assert csv_path.exists()
    assert dbg_path.exists()
    assert features

    measured = features[0].measured_width_mean_um
    assert abs(measured - 4.0) < 0.6
