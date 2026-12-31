"""Tests for the loop handoff contract."""

from __future__ import annotations

import json
from pathlib import Path

from optgdsmet.pipeline import HANDOFF_SCHEMA, write_loop_handoff


def test_write_loop_handoff_collects_metrics_and_artifacts(tmp_path: Path) -> None:
    out_dir = tmp_path / "run"
    (out_dir / "registration").mkdir(parents=True)
    (out_dir / "metrology" / "compare").mkdir(parents=True)
    (out_dir / "qc").mkdir(parents=True)
    (out_dir / "registration" / "transform.json").write_text(
        json.dumps(
            {
                "rms_um": 0.0,
                "overlay_median_edge_residual_um": 0.12,
                "overlay_p95_edge_residual_um": 0.31,
                "triangle_scale_ratio": 1.01,
                "triangle_angle_error_deg": 0.4,
                "pixel_size_um": 0.025,
                "registration_model": "affine",
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "metrics_summary.csv").write_text(
        "metric_name,value\niou,0.67\nedge_distance_p95_abs_um,1.2\n",
        encoding="utf-8",
    )
    (out_dir / "metrology" / "compare" / "compare_metrics.csv").write_text(
        "metric,value\niou,0.67\n",
        encoding="utf-8",
    )
    (out_dir / "registration" / "warped_to_gds.png").write_bytes(b"png")
    (out_dir / "qc" / "qc_overlay.png").write_bytes(b"png")
    (out_dir / "metrology" / "printed_from_image.gds").write_bytes(b"gds")

    path = write_loop_handoff(
        out_dir=out_dir,
        image_path=tmp_path / "image.tif",
        gds_path=tmp_path / "design.gds",
        config_path=tmp_path / "config.yaml",
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema"] == HANDOFF_SCHEMA
    assert payload["loop_role"] == "compare_design_to_fabrication"
    assert payload["metrics"]["iou"] == "0.67"
    assert payload["registration"]["overlay_median_edge_residual_um"] == 0.12
    assert "printed_gds" in payload["artifacts"]
    assert "performance_estimation" in payload["next_stages"]
