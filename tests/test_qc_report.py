"""Tests for QC report generation."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import gdstk
import numpy as np

from optgdsmet.reports.qc import detect_microscope_edges, generate_qc_report


def test_generate_qc_report_writes_html_and_assets(tmp_path: Path) -> None:
    """QC report should render expected 4 panels and artifact files."""
    image = np.full((120, 160), 180, dtype=np.uint8)
    image_path = tmp_path / "img.tif"
    assert cv2.imwrite(str(image_path), image)

    gds_path = tmp_path / "design.gds"
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell("TOP")
    cell.add(gdstk.rectangle((2.0, 2.0), (8.0, 6.0), layer=1, datatype=0))
    lib.write_gds(gds_path)

    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True)
    transform_path = out_dir / "transform.json"
    transform_payload = {
        "transform_px_to_um": [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 1.0]],
        "pixel_size_um": 0.1,
        "bbox_um": {"xmin": 0.0, "ymin": 0.0, "xmax": 16.0, "ymax": 12.0},
    }
    transform_path.write_text(json.dumps(transform_payload), encoding="utf-8")

    residuals_path = out_dir / "residuals.csv"
    residuals_path.write_text(
        "id,residual_norm_um,inlier\n0,0.10,1\n1,0.20,1\n",
        encoding="utf-8",
    )
    residual_quiver = out_dir / "residuals_quiver.png"
    assert cv2.imwrite(str(residual_quiver), np.full((40, 60, 3), 120, dtype=np.uint8))
    confidence_path = out_dir / "measurement_confidence_summary.csv"
    confidence_path.write_text(
        "metric,value\n"
        "confidence_threshold,0.450000\n"
        "feature_total,5\n"
        "feature_kept,4\n"
        "gap_total,2\n"
        "gap_kept,1\n"
        "feature_confidence_mean,0.620000\n"
        "gap_confidence_mean,0.510000\n",
        encoding="utf-8",
    )

    out_html = out_dir / "qc_report.html"
    generated = generate_qc_report(
        image_path=image_path,
        gds_path=gds_path,
        transform_path=transform_path,
        out_html=out_html,
        open_browser=False,
    )

    assert generated.exists()
    html = generated.read_text(encoding="utf-8")
    assert "Original Image" in html
    assert "Detections Overlay" in html
    assert "Warped Image (GDS Frame)" in html
    assert "GDS Overlay on Warped Image" in html
    assert "Microscope Edges + GDS" in html
    assert "Residual Quiver" in html
    assert "Measurement Confidence" in html
    assert "How To Interpret Outputs" in html
    assert "Data Graphs" in html
    assert "Residual Distribution" in html

    assets_dir = out_dir / "qc_report_assets"
    assert (assets_dir / "original.png").exists()
    assert (assets_dir / "detections_overlay.png").exists()
    assert (assets_dir / "warped_to_gds.png").exists()
    assert (assets_dir / "gds_overlay.png").exists()
    assert (assets_dir / "gds_edges_overlay.png").exists()
    assert (assets_dir / "residuals_quiver.png").exists()
    assert (assets_dir / "residual_hist.png").exists()


def test_detect_microscope_edges_finds_simple_boundary() -> None:
    """Edge detector should return non-empty mask on a high-contrast boundary."""
    img = np.full((120, 120), 30, dtype=np.uint8)
    img[30:90, 30:90] = 200
    edges = detect_microscope_edges(img)
    assert edges.shape == img.shape
    assert edges.dtype == np.uint8
    assert int(np.sum(edges > 0)) > 0
