"""Coordinate/sign convention tests for canonical warped GDS frame."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from optgdsmet.geometry.frame import GdsFrame
from optgdsmet.reports.qc import load_transform_metadata


def test_gds_frame_um_px_roundtrip() -> None:
    frame = GdsFrame(bbox_um=(10.0, 20.0, 110.0, 220.0), pixel_size_um=0.5)
    pts_um = np.array([[12.0, 30.0], [100.0, 200.0], [55.5, 44.0]], dtype=np.float64)
    pts_px = frame.um_to_px(pts_um)
    pts_back = frame.px_to_um(pts_px)
    assert np.allclose(pts_um, pts_back, atol=1e-9)


def test_frame_sign_convention_y_axis() -> None:
    frame = GdsFrame(bbox_um=(0.0, 0.0, 100.0, 100.0), pixel_size_um=1.0)
    top = np.array([[50.0, 90.0]], dtype=np.float64)
    bottom = np.array([[50.0, 10.0]], dtype=np.float64)
    top_px = frame.um_to_px(top)[0]
    bottom_px = frame.um_to_px(bottom)[0]
    # In image coordinates, larger y(um) should map to smaller row index.
    assert top_px[1] < bottom_px[1]


def test_transform_metadata_consistency_between_frame_and_qc(tmp_path: Path) -> None:
    payload = {
        "transform_px_to_um": [[0.06, 0.0, 5.0], [0.0, -0.06, 9.0], [0.0, 0.0, 1.0]],
        "pixel_size_um": 0.06,
        "bbox_um": {"xmin": 1.0, "ymin": 2.0, "xmax": 101.0, "ymax": 202.0},
    }
    path = tmp_path / "transform.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    frame = GdsFrame.from_transform_json(path)
    qc_meta = load_transform_metadata(path)
    assert frame.bbox_um == qc_meta.bbox_um
    assert abs(frame.pixel_size_um - qc_meta.pixel_size_um) < 1e-12
