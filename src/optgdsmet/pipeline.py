"""Stable analysis entrypoint and loop handoff contract.

This module is the Lego-piece surface for a design → fab → image → compare
loop. Callers can run the pipeline, then consume ``loop_handoff.json`` without
scraping the CLI log.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HANDOFF_SCHEMA = "optgdsmet.handoff.v1"


def _pipeline_version() -> str:
    try:
        from importlib.metadata import version

        return version("optgdsmet")
    except Exception:
        return "0.1.0"


@dataclass(frozen=True)
class AnalysisRequest:
    """Inputs for one design-vs-fabrication analysis."""

    image: Path
    gds: Path
    config: Path
    out: Path
    enable_cd: bool = True
    auto_correct_image: bool = False
    fiducials_px: Path | None = None
    skip_printed_gds: bool = False
    ecc_refine: bool = False


@dataclass
class AnalysisResult:
    """Outputs from one analysis run, ready for the next loop stage."""

    out_dir: Path
    handoff_path: Path
    metrics: dict[str, str] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    handoff: dict[str, Any] = field(default_factory=dict)


def _read_metric_map(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not rows:
        return {}
    if {"metric_name", "value"}.issubset(rows[0]):
        return {str(row["metric_name"]): str(row["value"]) for row in rows}
    if {"metric", "value"}.issubset(rows[0]):
        return {str(row["metric"]): str(row["value"]) for row in rows}
    return {str(k): str(v) for k, v in rows[0].items()}


def _existing(path: Path) -> str | None:
    return str(path) if path.exists() else None


def write_loop_handoff(
    *,
    out_dir: Path,
    image_path: Path,
    gds_path: Path,
    config_path: Path,
) -> Path:
    """Write the stable loop handoff document for downstream tools."""
    out_dir = Path(out_dir)
    transform_path = out_dir / "registration" / "transform.json"
    transform = {}
    if transform_path.exists():
        transform = json.loads(transform_path.read_text(encoding="utf-8"))

    metrics = _read_metric_map(out_dir / "metrics_summary.csv")
    compare = _read_metric_map(out_dir / "metrology" / "compare" / "compare_metrics.csv")
    artifacts = {
        "warped_image": _existing(out_dir / "registration" / "warped_to_gds.png"),
        "warped_image_full": _existing(out_dir / "registration" / "warped_to_gds_full.png"),
        "qc_overlay": _existing(out_dir / "qc" / "qc_overlay.png"),
        "qc_report": _existing(out_dir / "qc" / "qc_report.html"),
        "printed_gds": _existing(out_dir / "metrology" / "printed_from_image.gds"),
        "printed_mask": _existing(out_dir / "metrology" / "printed_mask.png"),
        "metrics_summary": _existing(out_dir / "metrics_summary.csv"),
        "metrics_per_feature": _existing(out_dir / "metrics_per_feature.csv"),
        "fab_rules_summary": _existing(
            out_dir / "metrology" / "fab_rules" / "fab_rules_summary.csv"
        ),
        "fab_rules_samples": _existing(
            out_dir / "metrology" / "fab_rules" / "fab_rules_samples.csv"
        ),
        "fiducial_controls": _existing(
            out_dir / "metrology" / "fab_rules" / "fiducial_controls.csv"
        ),
        "fiducial_cd_metrics": _existing(out_dir / "metrology" / "fiducial_cd_metrics.csv"),
        "fiducial_gap_metrics": _existing(out_dir / "metrology" / "fiducial_gap_metrics.csv"),
        "transform": _existing(transform_path),
        "geometry_bitmap": _existing(out_dir / "simulation" / "geometry_bitmap.png"),
    }
    payload = {
        "schema": HANDOFF_SCHEMA,
        "pipeline_version": _pipeline_version(),
        "generated_utc": datetime.now(UTC).isoformat(),
        "loop_role": "compare_design_to_fabrication",
        "inputs": {
            "image": str(image_path),
            "gds": str(gds_path),
            "config": str(config_path),
        },
        "registration": {
            "rms_um": transform.get("rms_um"),
            "overlay_median_edge_residual_um": transform.get("overlay_median_edge_residual_um"),
            "overlay_p95_edge_residual_um": transform.get("overlay_p95_edge_residual_um"),
            "triangle_scale_ratio": transform.get("triangle_scale_ratio"),
            "triangle_angle_error_deg": transform.get("triangle_angle_error_deg"),
            "pixel_size_um": transform.get("pixel_size_um"),
            "model": transform.get("registration_model"),
        },
        "metrics": metrics,
        "compare": compare,
        "artifacts": {key: value for key, value in artifacts.items() if value is not None},
        "next_stages": {
            "performance_estimation": {
                "consumes": ["artifacts.printed_gds", "artifacts.warped_image", "inputs.gds"],
                "produces": "simulation results for as-built vs design geometry",
            },
            "design_update": {
                "consumes": ["metrics", "compare", "artifacts.printed_gds"],
                "produces": "revised layout or process targets",
            },
        },
    }
    path = out_dir / "loop_handoff.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def run_analysis(request: AnalysisRequest) -> AnalysisResult:
    """Run the end-to-end pipeline and return the loop handoff."""
    from optgdsmet.cli.main import main as cli_main

    argv = [
        "run",
        "--image",
        str(request.image),
        "--gds",
        str(request.gds),
        "--config",
        str(request.config),
        "--out",
        str(request.out),
    ]
    if request.enable_cd:
        argv.append("--enable-cd")
    if request.auto_correct_image:
        argv.append("--auto-correct-image")
    if request.fiducials_px is not None:
        argv.extend(["--fiducials-px", str(request.fiducials_px)])
    if request.skip_printed_gds:
        argv.append("--skip-printed-gds")
    if request.ecc_refine:
        argv.append("--ecc-refine")

    rc = cli_main(argv)
    if rc != 0:
        raise RuntimeError(f"optgdsmet run failed with exit code {rc}")

    handoff_path = request.out / "loop_handoff.json"
    if not handoff_path.exists():
        handoff_path = write_loop_handoff(
            out_dir=request.out,
            image_path=request.image,
            gds_path=request.gds,
            config_path=request.config,
        )
    handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
    return AnalysisResult(
        out_dir=request.out,
        handoff_path=handoff_path,
        metrics=dict(handoff.get("metrics", {})),
        artifacts=dict(handoff.get("artifacts", {})),
        handoff=handoff,
    )
