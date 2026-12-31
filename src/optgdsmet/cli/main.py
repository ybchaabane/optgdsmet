"""CLI entrypoint definitions."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from optgdsmet import __version__ as PIPELINE_VERSION
from optgdsmet.config import FiducialSpec, PreprocessingConfig, load_config
from optgdsmet.gds.fiducials import (
    find_fiducial_regions,
    gap_touches_exclusion,
    infer_corner_fiducials_from_gds_mask,
    point_in_exclusion,
)
from optgdsmet.gds.layout import read_gds_polygons
from optgdsmet.gds.rasterize import (
    compute_bbox_from_center_size,
    compute_bbox_from_fiducials,
    compute_bbox_from_polygons,
    rasterize_polygons_cached,
)
from optgdsmet.io.files import ensure_parent
from optgdsmet.io.metadata import write_metrics_metadata
from optgdsmet.metrology.edge_cd import (
    run_measure_cd_cli,
    write_cd_feature_metrics_csv,
    write_cd_metrics_csv,
    write_gap_feature_metrics_csv,
)
from optgdsmet.metrology.edge_distance import (
    compute_signed_edge_distance_um,
    render_edge_distance_map,
    write_edge_distance_stats_csv,
)
from optgdsmet.metrology.fab_rules import (
    measure_fab_rules,
    measure_fiducial_controls,
    write_fab_rule_outputs,
    write_fiducial_controls_csv,
)
from optgdsmet.metrology.gds_compare import compare_gds_files
from optgdsmet.metrology.local_maps import write_local_map_from_points, write_local_map_from_raster
from optgdsmet.metrology.metrics import compute_metrics
from optgdsmet.metrology.printed import extract_printed_gds_from_warped
from optgdsmet.registration.alignment import (
    MatchedFiducials,
    RegistrationFit,
    ResidualSummary,
    compute_bbox_from_gds_points,
    estimate_affine_ransac,
    estimate_pixel_size_um,
    estimate_registration_auto_model,
    load_fiducials_csv,
    match_fiducials,
    points_apply_transform,
    refine_affine_with_ecc,
    refine_transform_weighted,
    split_inlier_outlier_indices,
    validate_alignment,
    warp_image_to_gds,
)
from optgdsmet.registration.contour import register_fiducial_free
from optgdsmet.registration.quality import measure_overlay_quality
from optgdsmet.reports.annotate import append_review_footer, display_pixel_size_um, format_metric
from optgdsmet.reports.outputs import (
    write_metrics_csv,
    write_overlay_image,
    write_per_feature_metrics_csv,
)
from optgdsmet.reports.qc import (
    detect_microscope_edges,
    generate_qc_report,
    overlay_gds_and_edges_on_warped,
)
from optgdsmet.vision.fiducials import (
    annotate_fiducials,
    detect_fiducials,
    extract_fiducial_geometry,
    refine_fiducial_centers,
)
from optgdsmet.vision.microscope import auto_correct_microscope_image, load_microscope_image


def build_parser() -> argparse.ArgumentParser:
    """Build top-level parser for CLI commands."""
    parser = argparse.ArgumentParser(
        prog="optgdsmet",
        description="Align microscope images to GDS and compute fabrication metrics.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run end-to-end analysis pipeline.")
    run_parser.add_argument("--image", type=Path, required=True, help="Path to microscope image.")
    run_parser.add_argument("--gds", type=Path, required=True, help="Path to GDS layout file.")
    run_parser.add_argument(
        "--fiducials-px",
        type=Path,
        required=False,
        default=None,
        help="Optional image-space fiducials CSV (id/x_px/y_px) to bypass auto detection.",
    )
    run_parser.add_argument(
        "--fiducials-gds",
        type=Path,
        required=False,
        default=None,
        help="Nominal fiducials in GDS microns. If omitted, inferred automatically from GDS.",
    )
    run_parser.add_argument("--config", type=Path, required=True, help="Pipeline config YAML.")
    run_parser.add_argument(
        "--out", type=Path, required=True, help="Output directory for run artifacts."
    )
    run_parser.add_argument(
        "--pre-crop-bottom-frac",
        type=float,
        default=0.0,
        help="Optional fraction [0,1) of bottom rows to zero before detect/register/warp.",
    )
    run_parser.add_argument(
        "--auto-correct-image",
        action="store_true",
        help="Apply deterministic image auto-correction before detection/registration.",
    )
    run_parser.add_argument(
        "--local-refine-fiducials",
        action="store_true",
        help="Refine matched fiducial centers locally before fitting transform.",
    )
    run_parser.add_argument(
        "--registration-model",
        type=str,
        choices=["affine", "similarity", "auto"],
        default="affine",
        help="Registration model selection.",
    )
    run_parser.add_argument(
        "--weighted-refine",
        action="store_true",
        help="Apply weighted robust transform refinement using fiducial quality scores.",
    )
    run_parser.add_argument(
        "--skip-printed-gds",
        action="store_true",
        help="Skip printed-mask extraction and GDS-vs-GDS compare steps.",
    )
    run_parser.add_argument(
        "--enable-cd",
        action="store_true",
        help="Enable design-guided CD/gap metrology step.",
    )
    run_parser.add_argument(
        "--ecc-refine",
        action="store_true",
        help="Force ECC refinement after fiducial registration.",
    )
    run_parser.add_argument(
        "--ecc-iterations",
        type=int,
        default=100,
        help="Max iterations for ECC refinement.",
    )
    run_parser.add_argument(
        "--cd-layer",
        type=str,
        default="1/0",
        help="Layer/datatype selector for CD metrology as L or L/D.",
    )
    run_parser.add_argument(
        "--edge-strength-quantile",
        type=float,
        default=0.70,
        help="Quantile in (0,1) for keeping stronger microscope edges.",
    )
    run_parser.add_argument(
        "--edge-min-component-area-px",
        type=int,
        default=40,
        help="Minimum connected edge component area in pixels.",
    )
    run_parser.add_argument(
        "--edge-max-design-distance-um",
        type=float,
        default=12.0,
        help="Keep edges only within this distance from design boundary (<=0 disables).",
    )
    run_parser.add_argument(
        "--edge-distance-map-clip-um",
        type=float,
        default=0.5,
        help="Absolute clip range in microns for edge-distance heatmap rendering.",
    )
    run_parser.add_argument(
        "--local-map-tile-um",
        type=float,
        default=None,
        help="Tile size in microns for local CD/gap/edge bias maps (config fallback if omitted).",
    )
    run_parser.add_argument(
        "--measurement-confidence-threshold",
        type=float,
        default=None,
        help="Confidence threshold in [0,1] for filtering CD/gap measurements (config fallback if omitted).",
    )

    rasterize_parser = subparsers.add_parser(
        "gds-rasterize",
        help="Read GDS polygons and rasterize to a binary mask image.",
    )
    rasterize_parser.add_argument(
        "--gds", type=Path, required=True, help="Path to source GDS file."
    )
    rasterize_parser.add_argument("--out", type=Path, required=True, help="Output PNG mask path.")
    rasterize_parser.add_argument(
        "--pixel-size-um", type=float, required=True, help="Raster pixel size in microns."
    )
    rasterize_parser.add_argument("--cell-name", type=str, default=None, help="Optional cell name.")
    rasterize_parser.add_argument(
        "--layers",
        type=str,
        default=None,
        help="Optional comma-separated layer list, e.g. '1,2,10'.",
    )
    rasterize_parser.add_argument(
        "--fiducials-csv",
        type=Path,
        default=None,
        help="Optional fiducials CSV with layout_x_um,layout_y_um columns.",
    )
    rasterize_parser.add_argument("--bbox-center-um-x", type=float, default=None)
    rasterize_parser.add_argument("--bbox-center-um-y", type=float, default=None)
    rasterize_parser.add_argument("--bbox-size-um-x", type=float, default=None)
    rasterize_parser.add_argument("--bbox-size-um-y", type=float, default=None)
    rasterize_parser.add_argument(
        "--bbox-margin-um", type=float, default=0.0, help="Optional bbox margin in microns."
    )
    rasterize_parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".cache/raster"),
        help="Cache directory for rasterized design masks.",
    )

    detect_parser = subparsers.add_parser(
        "detect-fiducials",
        help="Detect cross-in-box fiducials in a microscope image.",
    )
    detect_parser.add_argument("--image", type=Path, required=True, help="Input microscope image.")
    detect_parser.add_argument(
        "--out", type=Path, required=True, help="Annotated output image path."
    )
    detect_parser.add_argument("--csv", type=Path, required=True, help="Output detection CSV path.")
    detect_parser.add_argument(
        "--expected-size-px",
        type=float,
        default=40.0,
        help="Approximate fiducial outer size in pixels.",
    )
    detect_parser.add_argument(
        "--search-radius-px",
        type=float,
        default=30.0,
        help="Reserved search radius configuration value.",
    )
    detect_parser.add_argument(
        "--min-contrast",
        type=float,
        default=0.1,
        help="Minimum contrast threshold that triggers CLAHE preprocessing.",
    )
    detect_parser.add_argument(
        "--min-score",
        type=float,
        default=0.55,
        help="Minimum combined fiducial confidence score.",
    )
    detect_parser.add_argument(
        "--max-detections",
        type=int,
        default=64,
        help="Maximum number of detections to keep.",
    )
    detect_parser.add_argument(
        "--expected-count",
        type=int,
        default=0,
        help="Expected fiducial count (0 keeps all filtered detections).",
    )
    detect_parser.add_argument(
        "--corner-mode",
        type=str,
        default="none",
        choices=["none", "tl_bl_br"],
        help="Optional geometric prior for corner fiducials.",
    )
    detect_parser.add_argument(
        "--exclude-bottom-frac",
        type=float,
        default=0.0,
        help="Ignore detections in bottom fraction of image (e.g. SEM footer).",
    )
    detect_parser.add_argument(
        "--auto-correct-image",
        action="store_true",
        help="Apply deterministic image auto-correction before detection.",
    )

    register_parser = subparsers.add_parser(
        "register",
        help="Estimate pixel-to-GDS affine registration from fiducial correspondences.",
    )
    register_parser.add_argument(
        "--image", type=Path, required=True, help="Input microscope image."
    )
    register_parser.add_argument(
        "--gds", type=Path, default=None, help="Design GDS (required for --ecc-refine)."
    )
    register_parser.add_argument(
        "--fiducials-px",
        type=Path,
        required=True,
        help="Detected fiducials in pixel coordinates.",
    )
    register_parser.add_argument(
        "--fiducials-gds",
        type=Path,
        required=True,
        help="Nominal fiducials in GDS microns.",
    )
    register_parser.add_argument(
        "--out-dir", type=Path, required=True, help="Output artifact directory."
    )
    register_parser.add_argument(
        "--match-method",
        type=str,
        choices=["auto", "id", "ordered", "hungarian", "nearest"],
        default="auto",
        help="Correspondence matching strategy.",
    )
    register_parser.add_argument(
        "--match-gate",
        type=float,
        default=0.75,
        help="Normalized assignment gate for Hungarian/nearest matching.",
    )
    register_parser.add_argument(
        "--ransac-threshold-um",
        type=float,
        default=0.6,
        help="RANSAC reprojection threshold in microns.",
    )
    register_parser.add_argument(
        "--output-pixel-size-um",
        type=float,
        default=None,
        help="Optional output pixel size for warped image (auto-estimated if omitted).",
    )
    register_parser.add_argument(
        "--bbox-margin-um",
        type=float,
        default=5.0,
        help="Margin added around nominal GDS fiducials for warp bbox.",
    )
    register_parser.add_argument(
        "--excluded-out",
        type=Path,
        default=None,
        help="Optional output CSV for excluded (RANSAC outlier) fiducials.",
    )
    register_parser.add_argument(
        "--ecc-refine",
        action="store_true",
        help="Run ECC refinement after fiducial affine registration.",
    )
    register_parser.add_argument(
        "--ecc-iterations",
        type=int,
        default=100,
        help="Max iterations for ECC refinement.",
    )
    register_parser.add_argument(
        "--auto-correct-image",
        action="store_true",
        help="Apply deterministic image auto-correction before warping/refinement.",
    )
    register_parser.add_argument(
        "--local-refine-fiducials",
        action="store_true",
        help="Refine matched fiducial centers locally before fitting transform.",
    )
    register_parser.add_argument(
        "--registration-model",
        type=str,
        choices=["affine", "similarity", "auto"],
        default="affine",
        help="Registration model selection.",
    )
    register_parser.add_argument(
        "--weighted-refine",
        action="store_true",
        help="Apply weighted robust transform refinement using fiducial quality scores.",
    )

    qc_parser = subparsers.add_parser(
        "qc-report",
        help="Generate a four-panel QC HTML report with GDS overlay.",
    )
    qc_parser.add_argument("--image", type=Path, required=True, help="Input microscope image.")
    qc_parser.add_argument("--gds", type=Path, required=True, help="Input GDS layout.")
    qc_parser.add_argument(
        "--transform",
        type=Path,
        required=True,
        help="Transform JSON generated by register command.",
    )
    qc_parser.add_argument("--out", type=Path, required=True, help="Output QC HTML report path.")
    qc_parser.add_argument(
        "--cell-name", type=str, default=None, help="Optional GDS cell selection."
    )
    qc_parser.add_argument(
        "--layers",
        type=str,
        default=None,
        help="Optional comma-separated GDS layer list.",
    )
    qc_parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not attempt to open the report in a browser.",
    )
    qc_parser.add_argument(
        "--edge-strength-quantile",
        type=float,
        default=0.70,
        help="Quantile in (0,1) for keeping stronger microscope edges.",
    )
    qc_parser.add_argument(
        "--edge-min-component-area-px",
        type=int,
        default=40,
        help="Minimum connected edge component area in pixels.",
    )
    qc_parser.add_argument(
        "--edge-max-design-distance-um",
        type=float,
        default=12.0,
        help="Keep edges only within this distance from design boundary (<=0 disables).",
    )

    printed_parser = subparsers.add_parser(
        "extract-printed-gds",
        help="Prototype extraction of printed mask polygons and export to GDS.",
    )
    printed_parser.add_argument(
        "--warped-image",
        type=Path,
        required=True,
        help="Warped image in GDS coordinate frame.",
    )
    printed_parser.add_argument("--out", type=Path, required=True, help="Output GDS file path.")
    printed_parser.add_argument(
        "--debug", type=Path, default=None, help="Optional debug mask PNG path."
    )
    printed_parser.add_argument(
        "--transform-json",
        type=Path,
        default=None,
        help="Optional transform JSON (default: sibling transform.json).",
    )
    printed_parser.add_argument(
        "--design-prior-mask",
        type=Path,
        default=None,
        help="Optional design raster mask used as segmentation prior.",
    )
    printed_parser.add_argument("--layer", type=int, default=101, help="Output GDS layer number.")
    printed_parser.add_argument(
        "--min-component-area-px",
        type=int,
        default=30,
        help="Minimum connected component area in pixels.",
    )
    printed_parser.add_argument(
        "--min-polygon-area-px",
        type=float,
        default=20.0,
        help="Minimum contour area in pixels for polygon export.",
    )
    printed_parser.add_argument(
        "--simplify-tolerance-px",
        type=float,
        default=0.01,
        help="Contour simplification tolerance multiplier.",
    )

    compare_parser = subparsers.add_parser(
        "gds-compare",
        help="Compare two GDS files using XOR metrics and bias sweep.",
    )
    compare_parser.add_argument("--gds-a", type=Path, required=True, help="Reference/design GDS.")
    compare_parser.add_argument("--gds-b", type=Path, required=True, help="Printed/extracted GDS.")
    compare_parser.add_argument("--out", type=Path, required=True, help="Output directory.")
    compare_parser.add_argument("--cell-name-a", type=str, default=None)
    compare_parser.add_argument("--cell-name-b", type=str, default=None)
    compare_parser.add_argument(
        "--layers-a", type=str, default=None, help="Comma-separated layers for gds-a."
    )
    compare_parser.add_argument(
        "--layers-b", type=str, default=None, help="Comma-separated layers for gds-b."
    )
    compare_parser.add_argument("--bias-min-um", type=float, default=-1.0)
    compare_parser.add_argument("--bias-max-um", type=float, default=1.0)
    compare_parser.add_argument("--bias-step-um", type=float, default=0.02)
    compare_parser.add_argument("--xor-layer", type=int, default=201)
    compare_parser.add_argument(
        "--local-bias-tile-um",
        type=float,
        default=None,
        help="Optional tile size (um) for local best-fit bias map.",
    )

    cd_parser = subparsers.add_parser(
        "measure-cd",
        help="Design-guided edge metrology for CD and gap extraction.",
    )
    cd_parser.add_argument("--warped-image", type=Path, required=True)
    cd_parser.add_argument("--gds", type=Path, required=True)
    cd_parser.add_argument(
        "--layer",
        type=str,
        required=True,
        help="Layer/datatype selector as L or L/D (e.g., 1/0).",
    )
    cd_parser.add_argument("--out", type=Path, required=True, help="Output metrics CSV path.")
    cd_parser.add_argument(
        "--debug", type=Path, required=True, help="Output debug overlay PNG path."
    )
    cd_parser.add_argument("--transform-json", type=Path, default=None)
    cd_parser.add_argument("--cell-name", type=str, default=None)

    synth_parser = subparsers.add_parser(
        "generate-synthetic",
        help="Generate a synthetic GDS plus SEM and phase-contrast images.",
    )
    synth_parser.add_argument(
        "--out",
        type=Path,
        default=Path("out/synthetic"),
        help="Output directory for the synthetic demo assets.",
    )
    synth_parser.add_argument("--seed", type=int, default=7, help="Noise seed.")
    synth_parser.add_argument(
        "--no-fiducials",
        action="store_true",
        help="Omit cross-in-box fiducials so the layout can test fiducial-free registration.",
    )

    subparsers.add_parser("spec", help="Print path to SPEC.md.")
    return parser


def _parse_layers_arg(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    cleaned = [piece.strip() for piece in raw.split(",") if piece.strip()]
    if not cleaned:
        return None
    try:
        return [int(piece) for piece in cleaned]
    except ValueError as exc:
        raise ValueError("--layers must be a comma-separated list of integers.") from exc


def _read_layout_fiducials(fiducials_csv: Path) -> np.ndarray:
    points: list[tuple[float, float]] = []
    with fiducials_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                points.append((float(row["layout_x_um"]), float(row["layout_y_um"])))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    "Fiducials CSV must contain numeric layout_x_um and layout_y_um columns."
                ) from exc
    if not points:
        raise ValueError("Fiducials CSV has no rows.")
    return np.asarray(points, dtype=np.float64)


def _resolve_raster_bbox(
    args: argparse.Namespace, polygons: list[np.ndarray]
) -> tuple[float, float, float, float]:
    if args.fiducials_csv is not None:
        fiducials = _read_layout_fiducials(args.fiducials_csv)
        return compute_bbox_from_fiducials(fiducials, margin_um=args.bbox_margin_um)

    has_center = args.bbox_center_um_x is not None and args.bbox_center_um_y is not None
    has_size = args.bbox_size_um_x is not None and args.bbox_size_um_y is not None
    if has_center and has_size:
        return compute_bbox_from_center_size(
            center_um=(args.bbox_center_um_x, args.bbox_center_um_y),
            size_um=(args.bbox_size_um_x, args.bbox_size_um_y),
        )
    if has_center != has_size:
        raise ValueError(
            "Provide both center and size bbox args, or neither: "
            "--bbox-center-um-x/--bbox-center-um-y and --bbox-size-um-x/--bbox-size-um-y."
        )
    return compute_bbox_from_polygons(polygons, margin_um=args.bbox_margin_um)


def _save_residual_quiver(
    path: Path,
    nominal_um: np.ndarray,
    residual_um: np.ndarray,
    inlier_mask: np.ndarray,
    rms_um: float,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.quiver(
        nominal_um[:, 0],
        nominal_um[:, 1],
        residual_um[:, 0],
        residual_um[:, 1],
        angles="xy",
        scale_units="xy",
        scale=1.0,
        color="tab:red",
        width=0.003,
    )
    ax.scatter(
        nominal_um[:, 0], nominal_um[:, 1], c=np.where(inlier_mask, "tab:blue", "tab:gray"), s=20
    )
    ax.set_xlabel("GDS X (um)")
    ax.set_ylabel("GDS Y (um)")
    ax.set_title(f"Registration Residuals (RMS = {rms_um:.4f} um)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    ensure_parent(path)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _empty_matched_fiducials() -> MatchedFiducials:
    empty = np.zeros((0, 2), dtype=np.float64)
    return MatchedFiducials(ids=[], image_px=empty, gds_um=empty.copy())


def _fit_from_transform(transform_px_to_um: np.ndarray, rms_um: float) -> RegistrationFit:
    empty = np.zeros((0, 2), dtype=np.float64)
    return RegistrationFit(
        transform_px_to_um=np.asarray(transform_px_to_um, dtype=np.float64),
        inlier_mask=np.zeros((0,), dtype=bool),
        residuals=ResidualSummary(
            ids=[],
            predicted_um=empty,
            residuals_um=empty.copy(),
            rms_um=float(rms_um),
            rms_inliers_um=float(rms_um),
        ),
    )


def _count_csv_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        rows = list(reader)
    return max(0, len(rows) - 1)


def _load_fiducial_scores(path: Path) -> dict[str, float]:
    """Load fiducial confidence scores from detection CSV."""
    if not path.exists():
        return {}
    out: dict[str, float] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if (
            reader.fieldnames is None
            or "id" not in reader.fieldnames
            or "score" not in reader.fieldnames
        ):
            return {}
        for row in reader:
            fid = str(row.get("id", "")).strip()
            if not fid:
                continue
            try:
                out[fid] = float(row["score"])
            except (TypeError, ValueError):
                continue
    return out


def _boxes_px_to_um(
    boxes_px: list[tuple[int, int, int, int]],
    bbox_um: tuple[float, float, float, float],
    pixel_size_um: float,
) -> list[tuple[float, float, float, float]]:
    xmin, _, _, ymax = bbox_um
    boxes_um: list[tuple[float, float, float, float]] = []
    for x, y, w, h in boxes_px:
        boxes_um.append(
            (
                xmin + float(x) * pixel_size_um,
                ymax - float(y + h) * pixel_size_um,
                xmin + float(x + w) * pixel_size_um,
                ymax - float(y) * pixel_size_um,
            )
        )
    return boxes_um


def _gds_overlap_excluding_boxes(
    design_gds: Path,
    printed_gds: Path,
    boxes_um: list[tuple[float, float, float, float]],
    pixel_size_um: float,
) -> tuple[float, float, float]:
    design_polys = read_gds_polygons(design_gds)
    printed_polys = read_gds_polygons(printed_gds)
    bbox = compute_bbox_from_polygons([*design_polys, *printed_polys])
    pitch = float(pixel_size_um)
    design = rasterize_polygons_cached(design_polys, pixel_size_um=pitch, bbox_um=bbox).mask > 0
    printed = rasterize_polygons_cached(printed_polys, pixel_size_um=pitch, bbox_um=bbox).mask > 0
    xmin, _, _, ymax = bbox
    for x0, y0, x1, y1 in boxes_um:
        c0 = max(0, int(np.floor((x0 - xmin) / pitch)))
        c1 = min(design.shape[1], int(np.ceil((x1 - xmin) / pitch)))
        r0 = max(0, int(np.floor((ymax - y1) / pitch)))
        r1 = min(design.shape[0], int(np.ceil((ymax - y0) / pitch)))
        design[r0:r1, c0:c1] = False
        printed[r0:r1, c0:c1] = False
    xor_area = float(np.logical_xor(design, printed).sum()) * (pitch**2)
    return _mask_iou(design, printed), _mask_dice(design, printed), xor_area


def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = np.asarray(mask_a) > 0
    b = np.asarray(mask_b) > 0
    union = float(np.logical_or(a, b).sum())
    if union <= 0:
        return float("nan")
    return float(np.logical_and(a, b).sum()) / union


def _mask_dice(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = np.asarray(mask_a) > 0
    b = np.asarray(mask_b) > 0
    denom = float(a.sum() + b.sum())
    if denom <= 0:
        return float("nan")
    return 2.0 * float(np.logical_and(a, b).sum()) / denom


def _apply_pre_crop_bottom(image: np.ndarray, frac: float) -> np.ndarray:
    """Zero out bottom fraction of image rows (e.g., SEM footer area)."""
    if not (0.0 <= frac < 1.0):
        raise ValueError("--pre-crop-bottom-frac must be in [0, 1).")
    if frac <= 0.0:
        return image
    out = image.copy()
    h = out.shape[0]
    y0 = int(round((1.0 - frac) * h))
    y0 = max(0, min(h, y0))
    out[y0:, ...] = 0
    return out


def _fraction_points_in_bbox(
    points_xy: np.ndarray, bbox_um: tuple[float, float, float, float], pad_um: float = 0.0
) -> float:
    points = np.asarray(points_xy, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] == 0:
        return 0.0
    xmin, ymin, xmax, ymax = bbox_um
    xmin -= pad_um
    ymin -= pad_um
    xmax += pad_um
    ymax += pad_um
    inside = (
        (points[:, 0] >= xmin)
        & (points[:, 0] <= xmax)
        & (points[:, 1] >= ymin)
        & (points[:, 1] <= ymax)
    )
    return float(np.mean(inside.astype(np.float64)))


def _render_gds_debug_with_points(
    gds_mask: np.ndarray,
    bbox_um: tuple[float, float, float, float],
    pixel_size_um: float,
    points_um: np.ndarray,
    out_path: Path,
) -> None:
    """Render ingested GDS mask plus nominal fiducials for debug validation."""
    overlay = cv2.cvtColor((gds_mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    xmin, _, _, ymax = bbox_um
    for point in np.asarray(points_um, dtype=np.float64):
        # GdsFrame.um_to_px convention: subtract 0.5 so that the centre of
        # output pixel 0 corresponds to x = xmin + 0.5*pixel_size_um.
        col = int(round((point[0] - xmin) / pixel_size_um - 0.5))
        row = int(round((ymax - point[1]) / pixel_size_um - 0.5))
        if 0 <= row < overlay.shape[0] and 0 <= col < overlay.shape[1]:
            cv2.drawMarker(overlay, (col, row), (0, 0, 255), cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
    ensure_parent(out_path)
    if not cv2.imwrite(str(out_path), overlay):
        raise ValueError(f"Failed to write GDS debug overlay image: {out_path}")


def _render_warped_fiducials_debug(
    warped_image: np.ndarray,
    image_points_px: np.ndarray,
    gds_points_um: np.ndarray,
    transform_px_to_um: np.ndarray,
    bbox_um: tuple[float, float, float, float],
    pixel_size_um: float,
    out_path: Path,
) -> None:
    """Draw transformed image fiducials and nominal GDS fiducials in warped pixel frame."""
    canvas = (
        cv2.cvtColor(warped_image, cv2.COLOR_GRAY2BGR)
        if warped_image.ndim == 2
        else warped_image.copy()
    )

    xmin, _, _, ymax = bbox_um
    pred_um = points_apply_transform(
        np.asarray(image_points_px, dtype=np.float64), transform_px_to_um
    )
    gds_um = np.asarray(gds_points_um, dtype=np.float64)

    def to_pix(pts_um: np.ndarray) -> np.ndarray:
        # Match GdsFrame.um_to_px: centre of output pixel 0 is at
        # xmin + 0.5*pixel_size_um, so we subtract 0.5 from the raw ratio.
        cols = (pts_um[:, 0] - xmin) / pixel_size_um - 0.5
        rows = (ymax - pts_um[:, 1]) / pixel_size_um - 0.5
        return np.column_stack([cols, rows])

    pred_px = to_pix(pred_um)
    gds_px = to_pix(gds_um)

    for i in range(pred_px.shape[0]):
        p = (int(round(pred_px[i, 0])), int(round(pred_px[i, 1])))
        q = (int(round(gds_px[i, 0])), int(round(gds_px[i, 1])))
        cv2.drawMarker(
            canvas, p, (0, 0, 255), cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA
        )  # transformed image fid
        cv2.drawMarker(
            canvas, q, (0, 255, 0), cv2.MARKER_TILTED_CROSS, 14, 2, cv2.LINE_AA
        )  # nominal gds fid
        cv2.line(canvas, p, q, (255, 255, 0), 1, cv2.LINE_AA)

    ensure_parent(out_path)
    if not cv2.imwrite(str(out_path), canvas):
        raise ValueError(f"Failed to write warped fiducials debug image: {out_path}")


def _render_image_fiducials_debug(
    image: np.ndarray,
    image_points_px: np.ndarray,
    gds_points_um: np.ndarray,
    transform_px_to_um: np.ndarray,
    out_path: Path,
) -> None:
    """Draw detected image fiducials and inverse-projected GDS fiducials in image frame."""
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    inv_t = np.linalg.inv(transform_px_to_um)
    gds_as_image_px = points_apply_transform(np.asarray(gds_points_um, dtype=np.float64), inv_t)
    img_pts = np.asarray(image_points_px, dtype=np.float64)

    for i in range(img_pts.shape[0]):
        p = (int(round(img_pts[i, 0])), int(round(img_pts[i, 1])))
        q = (int(round(gds_as_image_px[i, 0])), int(round(gds_as_image_px[i, 1])))
        cv2.drawMarker(canvas, p, (0, 0, 255), cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)
        cv2.drawMarker(canvas, q, (0, 255, 0), cv2.MARKER_TILTED_CROSS, 14, 2, cv2.LINE_AA)
        cv2.line(canvas, p, q, (255, 255, 0), 1, cv2.LINE_AA)

    ensure_parent(out_path)
    if not cv2.imwrite(str(out_path), canvas):
        raise ValueError(f"Failed to write image fiducials debug image: {out_path}")


def _annotate_fiducial_points(
    image: np.ndarray,
    points_px: np.ndarray,
    ids: list[str] | None = None,
) -> np.ndarray:
    """Render fiducial points and IDs without requiring bbox metadata."""
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    points = np.asarray(points_px, dtype=np.float64)
    for i, point in enumerate(points):
        label = ids[i] if ids is not None and i < len(ids) else str(i)
        center = (int(round(float(point[0]))), int(round(float(point[1]))))
        cv2.drawMarker(canvas, center, (0, 0, 255), cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            label,
            (center[0] + 6, center[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _expanded_bbox_with_image_footprint(
    image_shape_hw: tuple[int, int],
    transform_px_to_um: np.ndarray,
    bbox_um: tuple[float, float, float, float],
    margin_um: float = 0.0,
) -> tuple[float, float, float, float]:
    """Return bbox covering both GDS bbox and transformed full image footprint."""
    h, w = image_shape_hw
    corners_px = np.array(
        [
            [0.0, 0.0],
            [max(0.0, w - 1.0), 0.0],
            [0.0, max(0.0, h - 1.0)],
            [max(0.0, w - 1.0), max(0.0, h - 1.0)],
        ],
        dtype=np.float64,
    )
    corners_um = points_apply_transform(corners_px, transform_px_to_um)

    xmin_i = float(np.min(corners_um[:, 0]))
    ymin_i = float(np.min(corners_um[:, 1]))
    xmax_i = float(np.max(corners_um[:, 0]))
    ymax_i = float(np.max(corners_um[:, 1]))

    xmin_g, ymin_g, xmax_g, ymax_g = bbox_um
    xmin = min(xmin_i, xmin_g) - margin_um
    ymin = min(ymin_i, ymin_g) - margin_um
    xmax = max(xmax_i, xmax_g) + margin_um
    ymax = max(ymax_i, ymax_g) + margin_um
    return (xmin, ymin, xmax, ymax)


def _map_image_corners_um(
    image_shape_hw: tuple[int, int], transform_px_to_um: np.ndarray
) -> np.ndarray:
    """Map image rectangle corners into GDS coordinates."""
    h, w = image_shape_hw
    corners = np.array(
        [
            [0.0, 0.0],
            [max(0.0, w - 1.0), 0.0],
            [max(0.0, w - 1.0), max(0.0, h - 1.0)],
            [0.0, max(0.0, h - 1.0)],
        ],
        dtype=np.float64,
    )
    return points_apply_transform(corners, transform_px_to_um)


def _polygon_signed_area(points: np.ndarray) -> float:
    """Compute signed area for a closed polygon vertex sequence."""
    pts = np.asarray(points, dtype=np.float64)
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _write_run_metrics_manifest(out_dir: Path, entries: list[dict[str, str]]) -> Path:
    path = out_dir / "metrics_metadata.json"
    payload = {
        "schema_version": "1.0.0",
        "pipeline_version": PIPELINE_VERSION,
        "generated_utc": datetime.now(UTC).isoformat(),
        "entries": entries,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    """Execute CLI and return process status code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger = logging.getLogger("optgdsmet.cli")

    if args.command == "spec":
        print("SPEC.md")
        return 0

    if args.command == "generate-synthetic":
        from optgdsmet.synth import generate_synthetic_demo

        demo = generate_synthetic_demo(
            args.out,
            seed=int(args.seed),
            with_fiducials=not bool(args.no_fiducials),
        )
        print(f"Wrote synthetic GDS: {demo.gds_path}")
        print(f"Wrote SEM image: {demo.sem_image_path}")
        print(f"Wrote phase-contrast image: {demo.phase_image_path}")
        print(f"Wrote config: {demo.config_path}")
        print(f"Wrote GDS fiducials: {demo.fiducials_gds_path}")
        print(f"Wrote truth metadata: {demo.truth_path}")
        return 0

    if args.command == "run":
        logger.info("Starting end-to-end run")
        cfg = load_config(args.config)
        out_dir: Path = args.out
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg_pixel_size_um = cfg.pixel_size_nm_per_px / 1000.0

        # Subdirectory layout:
        #   debug/        – intermediate rasters, preprocessed images, fiducial annotation
        #   registration/ – transform JSON, residuals, warped images, fiducial CSVs
        #   metrology/    – edge-distance maps, CD, compare XOR
        #   qc/           – HTML report and colour overlays
        debug_dir = out_dir / "debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
        reg_dir = out_dir / "registration"
        reg_dir.mkdir(parents=True, exist_ok=True)
        met_dir = out_dir / "metrology"
        met_dir.mkdir(parents=True, exist_ok=True)
        qc_dir = out_dir / "qc"
        qc_dir.mkdir(parents=True, exist_ok=True)

        # Debug: export exactly what GDS ingestion sees.
        logger.info("Debug: rasterize ingested GDS")
        ingested_polys = read_gds_polygons(args.gds)
        ingested_bbox = compute_bbox_from_polygons(ingested_polys, margin_um=0.0)
        ingested_raster = rasterize_polygons_cached(
            ingested_polys,
            pixel_size_um=cfg_pixel_size_um,
            bbox_um=ingested_bbox,
            cache_dir=debug_dir / ".cache_raster",
            cache_tag=f"ingested:{args.gds}:{cfg_pixel_size_um}",
        )
        ingested_png = debug_dir / "gds_ingested.png"
        if not cv2.imwrite(str(ingested_png), ingested_raster.mask * 255):
            raise ValueError(f"Failed to write ingested GDS debug image: {ingested_png}")
        ingested_meta = {
            "gds_path": str(args.gds),
            "pixel_size_um": float(cfg_pixel_size_um),
            "bbox_um": {
                "xmin": float(ingested_bbox[0]),
                "ymin": float(ingested_bbox[1]),
                "xmax": float(ingested_bbox[2]),
                "ymax": float(ingested_bbox[3]),
            },
            "polygon_count": int(len(ingested_polys)),
            "mask_shape": [int(ingested_raster.mask.shape[0]), int(ingested_raster.mask.shape[1])],
        }
        (debug_dir / "gds_ingested.json").write_text(
            json.dumps(ingested_meta, indent=2), encoding="utf-8"
        )

        # 1) Detect fiducials in image (or load user-provided fiducials)
        logger.info("Step 1/6: detect fiducials")
        image_raw = load_microscope_image(args.image)
        image_base = _apply_pre_crop_bottom(image_raw, args.pre_crop_bottom_frac)
        image = image_base
        image_overlay = image_base
        preprocess_meta: dict[str, float] = {}
        if args.auto_correct_image:
            preprocessing_cfg = cfg.preprocessing
            corr = auto_correct_microscope_image(image, preprocessing=preprocessing_cfg)
            image = corr.image
            preprocess_meta = corr.metadata
            # For visual overlay quality, skip flat-field subtraction to avoid
            # low-frequency shading artefacts in rendered outputs.
            overlay_cfg = dataclasses.replace(preprocessing_cfg, enable_flat_field=False)
            overlay_corr = auto_correct_microscope_image(image_base, preprocessing=overlay_cfg)
            image_overlay = overlay_corr.image
        preproc_path = debug_dir / "image_preprocessed.png"
        if not cv2.imwrite(str(preproc_path), image):
            raise ValueError(f"Failed to write preprocessed image debug file: {preproc_path}")
        overlay_preproc_path = debug_dir / "image_overlay_preprocessed.png"
        if not cv2.imwrite(str(overlay_preproc_path), image_overlay):
            raise ValueError(
                f"Failed to write overlay-preprocessed image debug file: {overlay_preproc_path}"
            )
        if preprocess_meta:
            (debug_dir / "image_preprocess_metadata.json").write_text(
                json.dumps(preprocess_meta, indent=2),
                encoding="utf-8",
            )

        fiducials_px_csv = reg_dir / "fiducials_px.csv"
        geometry_csv = reg_dir / "fiducial_geometry.csv"
        detection_ids: list[str] = []
        geometry = []
        skip_fiducial_detection = (
            args.fiducials_px is None
            and cfg.fiducial_spec.expected_count <= 0
            and cfg.fiducial_spec.corner_mode == "none"
        )
        if skip_fiducial_detection:
            with fiducials_px_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", "x_px", "y_px"])
            with geometry_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", "cross_x_px", "cross_y_px"])
            fiducials_annot = debug_dir / "fiducials_annot.png"
            annotated = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            if not cv2.imwrite(str(fiducials_annot), annotated):
                raise ValueError(f"Failed to write fiducial annotation image: {fiducials_annot}")
            logger.info("Skipping fiducial detection; contour registration will be used")
        elif args.fiducials_px is None:
            detect_cfg = FiducialSpec(
                expected_size_px=cfg.fiducial_spec.expected_size_px,
                search_radius_px=cfg.fiducial_spec.search_radius_px,
                min_contrast=cfg.fiducial_spec.min_contrast,
                min_score=cfg.fiducial_spec.min_score,
                max_detections=cfg.fiducial_spec.max_detections,
                expected_count=cfg.fiducial_spec.expected_count,
                corner_mode=cfg.fiducial_spec.corner_mode,
                exclude_bottom_frac=cfg.fiducial_spec.exclude_bottom_frac,
            )
            # Detect on the uncorrected image: CLAHE/flat-field can invent
            # false cross-in-box peaks, especially on optical micrographs.
            detections = detect_fiducials(image_base, config=detect_cfg)
            with fiducials_px_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    ["id", "x_px", "y_px", "score", "bbox_x", "bbox_y", "bbox_w", "bbox_h"]
                )
                for index, det in enumerate(detections):
                    if detect_cfg.corner_mode == "tl_bl_br" and len(detections) >= 3 and index < 3:
                        fid_id = ["TL", "BL", "BR"][index]
                    else:
                        fid_id = f"F{index + 1}"
                    detection_ids.append(fid_id)
                    writer.writerow(
                        [
                            fid_id,
                            f"{det.x_px:.4f}",
                            f"{det.y_px:.4f}",
                            f"{det.score:.4f}",
                            det.bbox_px[0],
                            det.bbox_px[1],
                            det.bbox_px[2],
                            det.bbox_px[3],
                        ]
                    )
            geometry = extract_fiducial_geometry(image_base, detections, ids=detection_ids)
            with geometry_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    [
                        "id",
                        "cross_x_px",
                        "cross_y_px",
                        "box_x_px",
                        "box_y_px",
                        "offset_x_px",
                        "offset_y_px",
                        "box_w_px",
                        "box_h_px",
                        "score",
                        "local_contrast",
                    ]
                )
                for g in geometry:
                    writer.writerow(
                        [
                            g.id,
                            f"{g.cross_x_px:.6f}",
                            f"{g.cross_y_px:.6f}",
                            f"{g.box_x_px:.6f}",
                            f"{g.box_y_px:.6f}",
                            f"{g.offset_x_px:.6f}",
                            f"{g.offset_y_px:.6f}",
                            g.box_w_px,
                            g.box_h_px,
                            f"{g.score:.6f}",
                            f"{g.local_contrast:.6f}",
                        ]
                    )
            fiducials_annot = debug_dir / "fiducials_annot.png"
            annotated = annotate_fiducials(image_base, detections)
            if not cv2.imwrite(str(fiducials_annot), annotated):
                raise ValueError(f"Failed to write fiducial annotation image: {fiducials_annot}")
            logger.info("Detected %d fiducials", len(detections))
        else:
            logger.info("Using provided image-space fiducials: %s", args.fiducials_px)
            provided = load_fiducials_csv(args.fiducials_px)
            detection_ids = [str(fid) for fid in provided.ids]
            with fiducials_px_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", "x_px", "y_px"])
                for fid, point in zip(detection_ids, provided.points, strict=False):
                    writer.writerow([fid, f"{point[0]:.4f}", f"{point[1]:.4f}"])

            with geometry_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    [
                        "id",
                        "cross_x_px",
                        "cross_y_px",
                        "box_x_px",
                        "box_y_px",
                        "offset_x_px",
                        "offset_y_px",
                        "box_w_px",
                        "box_h_px",
                        "score",
                        "local_contrast",
                    ]
                )

            fiducials_annot = debug_dir / "fiducials_annot.png"
            annotated = _annotate_fiducial_points(
                image=image,
                points_px=provided.points,
                ids=detection_ids,
            )
            if not cv2.imwrite(str(fiducials_annot), annotated):
                raise ValueError(f"Failed to write fiducial annotation image: {fiducials_annot}")
            logger.info("Loaded %d provided fiducials", provided.points.shape[0])

        # 2) Register to GDS
        logger.info("Step 2/6: register to GDS")
        use_fiducials = _count_csv_rows(fiducials_px_csv) >= 3
        if not use_fiducials:
            logger.info("Fewer than 3 image fiducials; using fiducial-free contour registration")
            matched = _empty_matched_fiducials()
            matched_image_px = matched.image_px
            fit = _fit_from_transform(np.eye(3, dtype=np.float64), rms_um=float("nan"))
            selected_model = "contour"
            _render_gds_debug_with_points(
                gds_mask=ingested_raster.mask,
                bbox_um=ingested_bbox,
                pixel_size_um=cfg_pixel_size_um,
                points_um=np.zeros((0, 2), dtype=np.float64),
                out_path=debug_dir / "gds_ingested_with_fiducials.png",
            )
        else:
            px_table = load_fiducials_csv(fiducials_px_csv)
        if use_fiducials:
            if args.fiducials_gds is None:
                inferred = infer_corner_fiducials_from_gds_mask(
                    ingested_raster.mask,
                    pixel_to_gds_affine=ingested_raster.pixel_to_gds_affine,
                    min_component_area_px=80,
                )
                fiducials_gds_csv = debug_dir / "fiducials_gds_auto.csv"
                with fiducials_gds_csv.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["id", "layout_x_um", "layout_y_um"])
                    for fid, point in zip(inferred.ids, inferred.points_um, strict=False):
                        writer.writerow([fid, f"{point[0]:.6f}", f"{point[1]:.6f}"])
                gds_auto_debug = debug_dir / "gds_fiducials_auto.png"
                if not cv2.imwrite(str(gds_auto_debug), inferred.debug_overlay_bgr):
                    raise ValueError(
                        f"Failed to write auto GDS fiducial debug image: {gds_auto_debug}"
                    )
                logger.info("Auto-inferred GDS fiducials written to %s", fiducials_gds_csv)
                gds_table = load_fiducials_csv(fiducials_gds_csv)
            else:
                gds_table = load_fiducials_csv(args.fiducials_gds)

            frac_inside = _fraction_points_in_bbox(gds_table.points, ingested_bbox, pad_um=1.0)
            _render_gds_debug_with_points(
                gds_mask=ingested_raster.mask,
                bbox_um=ingested_bbox,
                pixel_size_um=cfg_pixel_size_um,
                points_um=gds_table.points,
                out_path=debug_dir / "gds_ingested_with_fiducials.png",
            )
            if frac_inside < 0.5:
                raise ValueError(
                    "Most fiducials_gds points are outside ingested GDS bbox. "
                    "fiducials_gds.csv likely uses a different coordinate frame than design.gds. "
                    f"inside_fraction={frac_inside:.2f}, bbox_um={ingested_bbox}"
                )
            matched = match_fiducials(px_table, gds_table, method="auto", gate=0.75)
            matched_image_px = matched.image_px
            if args.local_refine_fiducials:
                refine_window = max(21, int(round(1.35 * cfg.fiducial_spec.expected_size_px)))
                matched_image_px = refine_fiducial_centers(
                    image=image_base,
                    initial_points_px=matched.image_px,
                    window_size_px=refine_window,
                )
                refined_csv = reg_dir / "fiducials_px_refined.csv"
                with refined_csv.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["id", "x_px", "y_px"])
                    for fid, point in zip(matched.ids, matched_image_px, strict=False):
                        writer.writerow([fid, f"{point[0]:.6f}", f"{point[1]:.6f}"])

            if args.registration_model == "auto":
                fit, selected_model = estimate_registration_auto_model(
                    matched_image_px,
                    matched.gds_um,
                    ids=matched.ids,
                    ransac_reproj_threshold_um=cfg.ransac_threshold_um,
                )
            else:
                fit = estimate_affine_ransac(
                    matched_image_px,
                    matched.gds_um,
                    ids=matched.ids,
                    ransac_reproj_threshold_um=cfg.ransac_threshold_um,
                    model=args.registration_model,
                )
                selected_model = args.registration_model
            base_fit = fit
            if args.weighted_refine and matched_image_px.shape[0] <= 3:
                logger.warning(
                    "Skipping --weighted-refine for %d fiducials (requires >3 for stability).",
                    matched_image_px.shape[0],
                )
            elif args.weighted_refine:
                geom_map = {g.id: g for g in geometry}
                weights = np.array(
                    [
                        (
                            max(0.1, geom_map.get(fid, geometry[0]).score)
                            * (0.5 + geom_map.get(fid, geometry[0]).local_contrast)
                            if geometry
                            else 1.0
                        )
                        for fid in matched.ids
                    ],
                    dtype=np.float64,
                )
                refined_fit = refine_transform_weighted(
                    matched_image_px,
                    matched.gds_um,
                    initial_transform_px_to_um=base_fit.transform_px_to_um,
                    weights=weights,
                    model=selected_model,
                    huber_scale_um=0.6,
                    ids=matched.ids,
                )
                # Safety gate: reject refined transforms that mirror or diverge too far.
                corners_before = _map_image_corners_um(
                    (image_overlay.shape[0], image_overlay.shape[1]),
                    base_fit.transform_px_to_um,
                )
                corners_after = _map_image_corners_um(
                    (image_overlay.shape[0], image_overlay.shape[1]),
                    refined_fit.transform_px_to_um,
                )
                area_before = _polygon_signed_area(corners_before)
                area_after = _polygon_signed_area(corners_after)
                corner_shift_um = float(
                    np.mean(np.linalg.norm(corners_after - corners_before, axis=1))
                )
                if (
                    area_before * area_after <= 0.0
                    or corner_shift_um > 25.0
                    or refined_fit.residuals.rms_um > base_fit.residuals.rms_um
                ):
                    logger.warning(
                        "Rejecting weighted refinement (chirality/shift/rms guard): area_before=%.3f area_after=%.3f corner_shift=%.3f um rms_before=%.4f rms_after=%.4f",
                        area_before,
                        area_after,
                        corner_shift_um,
                        base_fit.residuals.rms_um,
                        refined_fit.residuals.rms_um,
                    )
                    fit = base_fit
                else:
                    fit = refined_fit
        logger.info("Registration model used: %s", selected_model)
        inlier_idx, outlier_idx = split_inlier_outlier_indices(fit.inlier_mask)
        logger.info("Registration inliers=%d outliers=%d", len(inlier_idx), len(outlier_idx))

        excluded_csv = reg_dir / "fiducials_excluded.csv"
        with excluded_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["id", "image_x_px", "image_y_px", "nominal_x_um", "nominal_y_um"])
            for i in outlier_idx:
                writer.writerow(
                    [
                        matched.ids[i],
                        f"{matched_image_px[i, 0]:.6f}",
                        f"{matched_image_px[i, 1]:.6f}",
                        f"{matched.gds_um[i, 0]:.6f}",
                        f"{matched.gds_um[i, 1]:.6f}",
                    ]
                )

        bbox_um = ingested_bbox

        contour = register_fiducial_free(
            image=image_overlay,
            polygons=ingested_polys,
            bbox_um=bbox_um,
            pixel_size_um=cfg_pixel_size_um,
            initial_transform_px_to_um=fit.transform_px_to_um if use_fiducials else None,
        )
        if not use_fiducials:
            fit = _fit_from_transform(
                contour.transform_px_to_um,
                rms_um=float(contour.median_chamfer_px) * cfg_pixel_size_um,
            )
            selected_model = contour.method
            logger.info(
                "Contour registration score=%.4f median_chamfer=%.3f px",
                contour.score,
                contour.median_chamfer_px,
            )
        else:
            # Keep-best uses the metrology pitch so a coarse score cannot
            # discard a contour pose that improves the reported overlay.
            design_contour_raster = rasterize_polygons_cached(
                ingested_polys,
                pixel_size_um=cfg_pixel_size_um,
                bbox_um=bbox_um,
                cache_dir=debug_dir / ".cache_raster",
                cache_tag=f"{args.gds}:{bbox_um}:{cfg_pixel_size_um}:contour_refine",
            )
            warped_fid = warp_image_to_gds(
                image_overlay,
                fit.transform_px_to_um,
                bbox_um=bbox_um,
                pixel_size_um=cfg_pixel_size_um,
            )
            warped_contour = warp_image_to_gds(
                image_overlay,
                contour.transform_px_to_um,
                bbox_um=bbox_um,
                pixel_size_um=cfg_pixel_size_um,
            )
            fid_quality = measure_overlay_quality(
                warped_fid.warped_image, design_contour_raster.mask, cfg_pixel_size_um
            )
            contour_quality = measure_overlay_quality(
                warped_contour.warped_image, design_contour_raster.mask, cfg_pixel_size_um
            )
            best_transform = fit.transform_px_to_um
            best_median = fid_quality.median_edge_residual_um
            best_model = selected_model
            if np.isfinite(contour_quality.median_edge_residual_um) and (
                not np.isfinite(best_median)
                or contour_quality.median_edge_residual_um <= best_median + 1e-6
            ):
                best_transform = contour.transform_px_to_um
                best_median = contour_quality.median_edge_residual_um
                best_model = f"{selected_model}+contour"

            if (not np.isfinite(best_median)) or best_median > 0.25:
                standalone = register_fiducial_free(
                    image=image_overlay,
                    polygons=ingested_polys,
                    bbox_um=bbox_um,
                    pixel_size_um=cfg_pixel_size_um,
                    initial_transform_px_to_um=None,
                )
                warped_standalone = warp_image_to_gds(
                    image_overlay,
                    standalone.transform_px_to_um,
                    bbox_um=bbox_um,
                    pixel_size_um=cfg_pixel_size_um,
                )
                standalone_quality = measure_overlay_quality(
                    warped_standalone.warped_image,
                    design_contour_raster.mask,
                    cfg_pixel_size_um,
                )
                if np.isfinite(standalone_quality.median_edge_residual_um) and (
                    not np.isfinite(best_median)
                    or standalone_quality.median_edge_residual_um <= best_median + 1e-6
                ):
                    best_transform = standalone.transform_px_to_um
                    best_median = standalone_quality.median_edge_residual_um
                    best_model = "contour"

            if best_model != selected_model:
                logger.info(
                    "Contour registration accepted: median overlay %.4f -> %.4f µm (%s)",
                    fid_quality.median_edge_residual_um,
                    best_median,
                    best_model,
                )
                fit = fit.__class__(
                    transform_px_to_um=best_transform,
                    inlier_mask=fit.inlier_mask,
                    residuals=fit.residuals,
                )
                selected_model = best_model
            else:
                logger.info(
                    "Contour refinement rejected: median overlay %.4f µm vs fiducial %.4f µm",
                    contour_quality.median_edge_residual_um,
                    fid_quality.median_edge_residual_um,
                )

        pixel_size_um = estimate_pixel_size_um(fit.transform_px_to_um)
        microscope_pixel_size_um = float(pixel_size_um)
        logger.info(
            "Warp pixel size estimated from affine: %.6f um/px (config: %.6f um/px)",
            pixel_size_um,
            cfg_pixel_size_um,
        )
        annot_path = debug_dir / "fiducials_annot.png"
        if annot_path.exists() and microscope_pixel_size_um > 0.0:
            annot_image = cv2.imread(str(annot_path), cv2.IMREAD_COLOR)
            if annot_image is not None:
                annotated_review = append_review_footer(
                    annot_image,
                    pixel_size_um=microscope_pixel_size_um,
                    legend=[((0, 0, 255), "detected mark")],
                )
                if not cv2.imwrite(str(annot_path), annotated_review):
                    raise ValueError(f"Failed to write fiducial annotation image: {annot_path}")
        # Always use the config pixel size for warp output so the warped image,
        # GDS raster mask, and all downstream metrology share an identical pixel
        # grid.  The affine-derived value is logged above purely as a diagnostic
        # (large divergence from config indicates the pixel_size_nm_per_px
        # setting is inaccurate).
        pixel_size_um = cfg_pixel_size_um

        # Run alignment diagnostic: logs per-fiducial residuals at DEBUG level.
        # For a 3-point exact affine the rms_inliers_um should be < 1e-3 µm.
        # Larger residuals indicate a centroid convention mismatch that biases
        # the warp.
        logger.info("Alignment validation (see DEBUG log for per-fiducial detail):")
        alignment_report = validate_alignment(matched, fit, image_px_override=matched_image_px)
        logger.info(
            "  rms_all=%.4f µm  rms_inliers=%.4f µm  n_inliers=%d/%d",
            alignment_report["rms_um"],
            alignment_report["rms_inliers_um"],
            int(np.sum(fit.inlier_mask)),
            len(matched.ids),
        )

        warped = warp_image_to_gds(
            image_overlay, fit.transform_px_to_um, bbox_um=bbox_um, pixel_size_um=pixel_size_um
        )
        design_overlay_raster = rasterize_polygons_cached(
            ingested_polys,
            pixel_size_um=pixel_size_um,
            bbox_um=bbox_um,
            cache_dir=debug_dir / ".cache_raster",
            cache_tag=f"{args.gds}:{bbox_um}:{pixel_size_um}:overlay_quality",
        )
        image_fiducials_um = points_apply_transform(matched_image_px, fit.transform_px_to_um)
        fiducial_regions = find_fiducial_regions(
            design_overlay_raster.mask,
            design_overlay_raster.pixel_to_gds_affine,
        )
        exclusion_mask = None if fiducial_regions is None else fiducial_regions.exclusion_mask
        overlay_quality = measure_overlay_quality(
            warped.warped_image,
            design_overlay_raster.mask,
            pixel_size_um,
            image_fiducials_um=image_fiducials_um,
            gds_fiducials_um=matched.gds_um,
            exclusion_mask=exclusion_mask,
        )
        fiducial_overlay_median_um = float("nan")
        if exclusion_mask is not None:
            fiducial_overlay = measure_overlay_quality(
                warped.warped_image,
                design_overlay_raster.mask,
                pixel_size_um,
                exclusion_mask=(exclusion_mask == 0).astype(np.uint8),
            )
            fiducial_overlay_median_um = float(fiducial_overlay.median_edge_residual_um)
        logger.info(
            "Overlay quality: median_edge=%.4f µm  p95_edge=%.4f µm  triangle_scale=%.4f  angle_err=%.3f deg",
            overlay_quality.median_edge_residual_um,
            overlay_quality.p95_edge_residual_um,
            overlay_quality.triangle_scale_ratio,
            overlay_quality.triangle_angle_error_deg,
        )

        ecc_enabled = (
            bool(getattr(args, "ecc_refine", False))
            or bool(cfg.thresholds.get("ecc_refine", 0.0))
            or bool(cfg.thresholds.get("ecc_refine_enabled", 0.0))
        )
        if (
            not ecc_enabled
            and np.isfinite(overlay_quality.median_edge_residual_um)
            and overlay_quality.median_edge_residual_um > 0.20
        ):
            logger.info(
                "Median overlay residual %.4f µm exceeds 0.20 µm; attempting ECC refinement",
                overlay_quality.median_edge_residual_um,
            )
            ecc_enabled = True
        if ecc_enabled:
            refined_transform, ecc_cc = refine_affine_with_ecc(
                image=image_overlay,
                transform_px_to_um=fit.transform_px_to_um,
                design_mask_gds_frame=design_overlay_raster.mask * 255,
                bbox_um=bbox_um,
                pixel_size_um=pixel_size_um,
                number_of_iterations=int(getattr(args, "ecc_iterations", 100) or 100),
            )
            warped_ecc = warp_image_to_gds(
                image_overlay,
                refined_transform,
                bbox_um=bbox_um,
                pixel_size_um=pixel_size_um,
            )
            ecc_quality = measure_overlay_quality(
                warped_ecc.warped_image,
                design_overlay_raster.mask,
                pixel_size_um,
                image_fiducials_um=points_apply_transform(matched_image_px, refined_transform),
                gds_fiducials_um=matched.gds_um,
                exclusion_mask=exclusion_mask,
            )
            improved = (
                np.isfinite(ecc_cc)
                and np.isfinite(ecc_quality.median_edge_residual_um)
                and (
                    not np.isfinite(overlay_quality.median_edge_residual_um)
                    or ecc_quality.median_edge_residual_um
                    <= overlay_quality.median_edge_residual_um + 1e-6
                )
            )
            if improved:
                logger.info(
                    "ECC accepted (cc=%.4f): median overlay %.4f -> %.4f µm",
                    ecc_cc if np.isfinite(ecc_cc) else float("nan"),
                    overlay_quality.median_edge_residual_um,
                    ecc_quality.median_edge_residual_um,
                )
                fit = fit.__class__(
                    transform_px_to_um=refined_transform,
                    inlier_mask=fit.inlier_mask,
                    residuals=fit.residuals,
                )
                warped = warped_ecc
                overlay_quality = ecc_quality
            else:
                logger.warning(
                    "ECC rejected: median overlay %.4f µm did not improve %.4f µm",
                    ecc_quality.median_edge_residual_um,
                    overlay_quality.median_edge_residual_um,
                )
        _render_warped_fiducials_debug(
            warped_image=warped.warped_image,
            image_points_px=matched_image_px,
            gds_points_um=matched.gds_um,
            transform_px_to_um=fit.transform_px_to_um,
            bbox_um=bbox_um,
            pixel_size_um=pixel_size_um,
            out_path=reg_dir / "warped_fiducials_debug.png",
        )
        bbox_full_um = _expanded_bbox_with_image_footprint(
            image_shape_hw=(image_base.shape[0], image_base.shape[1]),
            transform_px_to_um=fit.transform_px_to_um,
            bbox_um=bbox_um,
            margin_um=1.0,
        )
        warped_full = warp_image_to_gds(
            image_overlay,
            fit.transform_px_to_um,
            bbox_um=bbox_full_um,
            pixel_size_um=pixel_size_um,
        )
        _render_warped_fiducials_debug(
            warped_image=warped_full.warped_image,
            image_points_px=matched_image_px,
            gds_points_um=matched.gds_um,
            transform_px_to_um=fit.transform_px_to_um,
            bbox_um=bbox_full_um,
            pixel_size_um=pixel_size_um,
            out_path=reg_dir / "warped_fiducials_debug_full.png",
        )
        _render_image_fiducials_debug(
            image=image_overlay,
            image_points_px=matched_image_px,
            gds_points_um=matched.gds_um,
            transform_px_to_um=fit.transform_px_to_um,
            out_path=reg_dir / "image_fiducials_debug.png",
        )

        transform_path = reg_dir / "transform.json"
        transform_full_path = reg_dir / "transform_full.json"
        residuals_path = reg_dir / "residuals.csv"
        warped_path = reg_dir / "warped_to_gds.png"
        warped_full_path = reg_dir / "warped_to_gds_full.png"
        residual_plot_path = reg_dir / "residuals_quiver.png"

        transform_payload = {
            "transform_px_to_um": fit.transform_px_to_um.tolist(),
            "linear_2x2": fit.transform_px_to_um[:2, :2].tolist(),
            "offset_um": fit.transform_px_to_um[:2, 2].tolist(),
            "rms_um": fit.residuals.rms_um,
            "rms_inliers_um": float(fit.residuals.rms_inliers_um),
            "inlier_count": int(np.sum(fit.inlier_mask)),
            "num_points": int(len(matched.ids)),
            "registration_model": selected_model,
            "weighted_refine": bool(args.weighted_refine),
            "overlay_median_edge_residual_um": float(overlay_quality.median_edge_residual_um),
            "overlay_p95_edge_residual_um": float(overlay_quality.p95_edge_residual_um),
            "triangle_scale_ratio": float(overlay_quality.triangle_scale_ratio),
            "triangle_angle_error_deg": float(overlay_quality.triangle_angle_error_deg),
            "pixel_size_um": float(pixel_size_um),
            "bbox_um": {
                "xmin": bbox_um[0],
                "ymin": bbox_um[1],
                "xmax": bbox_um[2],
                "ymax": bbox_um[3],
            },
        }
        transform_path.write_text(json.dumps(transform_payload, indent=2), encoding="utf-8")
        transform_full_payload = {
            **transform_payload,
            "bbox_um": {
                "xmin": bbox_full_um[0],
                "ymin": bbox_full_um[1],
                "xmax": bbox_full_um[2],
                "ymax": bbox_full_um[3],
            },
        }
        transform_full_path.write_text(
            json.dumps(transform_full_payload, indent=2), encoding="utf-8"
        )

        with residuals_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "id",
                    "image_x_px",
                    "image_y_px",
                    "nominal_x_um",
                    "nominal_y_um",
                    "predicted_x_um",
                    "predicted_y_um",
                    "residual_x_um",
                    "residual_y_um",
                    "residual_norm_um",
                    "inlier",
                ]
            )
            for i, fid in enumerate(matched.ids):
                rx = float(fit.residuals.residuals_um[i, 0])
                ry = float(fit.residuals.residuals_um[i, 1])
                writer.writerow(
                    [
                        fid,
                        f"{matched_image_px[i, 0]:.6f}",
                        f"{matched_image_px[i, 1]:.6f}",
                        f"{matched.gds_um[i, 0]:.6f}",
                        f"{matched.gds_um[i, 1]:.6f}",
                        f"{fit.residuals.predicted_um[i, 0]:.6f}",
                        f"{fit.residuals.predicted_um[i, 1]:.6f}",
                        f"{rx:.6f}",
                        f"{ry:.6f}",
                        f"{np.hypot(rx, ry):.6f}",
                        int(fit.inlier_mask[i]),
                    ]
                )
        write_metrics_metadata(residuals_path, metric_scope="per_feature")

        if not cv2.imwrite(str(warped_path), warped.warped_image):
            raise ValueError(f"Failed to write warped image: {warped_path}")
        if not cv2.imwrite(str(warped_full_path), warped_full.warped_image):
            raise ValueError(f"Failed to write full warped image: {warped_full_path}")
        edges_mask_path = met_dir / "warped_edges.png"
        edges_overlay_path = met_dir / "gds_edges_overlay.png"
        edge_distance_stats_path = met_dir / "edge_distance_stats.csv"
        edge_distance_map_path = met_dir / "edge_distance_map.png"
        edge_distance_raster_path = met_dir / "edge_distance_signed_um.npy"
        design_full_raster = rasterize_polygons_cached(
            ingested_polys,
            pixel_size_um=pixel_size_um,
            bbox_um=bbox_full_um,
            cache_dir=debug_dir / ".cache_raster",
            cache_tag=f"{args.gds}:{bbox_full_um}:{pixel_size_um}:edge_distance",
        )
        edge_max_design_distance_px: float | None = None
        if float(args.edge_max_design_distance_um) > 0.0:
            edge_max_design_distance_px = float(args.edge_max_design_distance_um / pixel_size_um)
        warped_edges = detect_microscope_edges(
            warped_full.warped_image,
            edge_strength_quantile=args.edge_strength_quantile,
            min_component_area_px=args.edge_min_component_area_px,
            design_mask=design_full_raster.mask,
            max_design_distance_px=edge_max_design_distance_px,
        )
        if not cv2.imwrite(str(edges_mask_path), warped_edges):
            raise ValueError(f"Failed to write warped edge mask: {edges_mask_path}")
        edges_overlay = overlay_gds_and_edges_on_warped(
            warped_full.warped_image,
            polygons_um=ingested_polys,
            bbox_um=bbox_full_um,
            pixel_size_um=pixel_size_um,
            edges=warped_edges,
        )
        edges_overlay_preview = edges_overlay
        overlay_h, overlay_w = edges_overlay.shape[:2]
        overlay_longest = max(overlay_h, overlay_w)
        if overlay_longest > 1400:
            overlay_scale = 1400.0 / float(overlay_longest)
            edges_overlay_preview = cv2.resize(
                edges_overlay,
                (
                    max(1, int(round(overlay_w * overlay_scale))),
                    max(1, int(round(overlay_h * overlay_scale))),
                ),
                interpolation=cv2.INTER_AREA,
            )
        display_pixel_um = display_pixel_size_um(
            pixel_size_um,
            edges_overlay.shape[1],
            edges_overlay_preview.shape[1],
        )
        edges_overlay_preview = append_review_footer(
            edges_overlay_preview,
            pixel_size_um=display_pixel_um,
            legend=[
                ((255, 255, 0), "microscope edges"),
                ((0, 255, 255), "design contour"),
            ],
            metrics=[
                line
                for line in (
                    format_metric(
                        "overlay",
                        overlay_quality.median_edge_residual_um,
                        "um",
                    ),
                )
                if line is not None
            ],
        )
        if not cv2.imwrite(str(edges_overlay_path), edges_overlay_preview):
            raise ValueError(f"Failed to write edges overlay image: {edges_overlay_path}")
        exclusion_full = None
        if exclusion_mask is not None:
            exclusion_full = np.zeros(design_full_raster.mask.shape, dtype=np.uint8)
            xmin_o, _, _, ymax_o = bbox_um
            xmin_f, _, _, ymax_f = bbox_full_um
            col0 = int(round((xmin_o - xmin_f) / pixel_size_um))
            row0 = int(round((ymax_f - ymax_o) / pixel_size_um))
            eh, ew = exclusion_mask.shape
            exclusion_full[row0 : row0 + eh, col0 : col0 + ew] = exclusion_mask
        edge_distance = compute_signed_edge_distance_um(
            edge_mask=warped_edges,
            design_mask=design_full_raster.mask,
            pixel_size_um=pixel_size_um,
            exclusion_mask=exclusion_full,
        )
        write_edge_distance_stats_csv(edge_distance_stats_path, edge_distance.summary)
        np.save(edge_distance_raster_path, edge_distance.signed_distance_um.astype(np.float32))
        edge_distance_map = render_edge_distance_map(
            signed_distance_um=edge_distance.signed_distance_um,
            edge_mask=warped_edges,
            clip_um=args.edge_distance_map_clip_um,
        )
        edge_map_preview = edge_distance_map
        map_h, map_w = edge_distance_map.shape[:2]
        map_longest = max(map_h, map_w)
        if map_longest > 1400:
            map_scale = 1400.0 / float(map_longest)
            edge_map_preview = cv2.resize(
                edge_distance_map,
                (
                    max(1, int(round(map_w * map_scale))),
                    max(1, int(round(map_h * map_scale))),
                ),
                interpolation=cv2.INTER_AREA,
            )
        if not cv2.imwrite(str(edge_distance_map_path), edge_map_preview):
            raise ValueError(f"Failed to write edge-distance map: {edge_distance_map_path}")
        local_map_tile_um = (
            float(args.local_map_tile_um)
            if args.local_map_tile_um is not None
            else float(cfg.thresholds.get("local_map_tile_um", 10.0))
        )
        local_edge_map = write_local_map_from_raster(
            raster_values=edge_distance.signed_distance_um,
            valid_mask=warped_edges,
            bbox_um=bbox_full_um,
            tile_um=local_map_tile_um,
            out_csv=met_dir / "local_edge_bias_map.csv",
            out_png=met_dir / "local_edge_bias_map.png",
            metric_name="edge_bias_um",
            title="Local Signed Edge Bias (um)",
        )

        if matched.gds_um.shape[0] > 0:
            _save_residual_quiver(
                residual_plot_path,
                nominal_um=matched.gds_um,
                residual_um=fit.residuals.residuals_um,
                inlier_mask=fit.inlier_mask,
                rms_um=fit.residuals.rms_um,
            )

        # 3) QC report
        logger.info("Step 3/6: generate QC report")
        qc_report = qc_dir / "qc_report.html"
        generate_qc_report(
            image_path=overlay_preproc_path,
            gds_path=args.gds,
            transform_path=transform_full_path,
            out_html=qc_report,
            warped_image_path=warped_full_path,
            edge_strength_quantile=args.edge_strength_quantile,
            edge_min_component_area_px=args.edge_min_component_area_px,
            edge_max_design_distance_um=args.edge_max_design_distance_um,
            edges_path=edges_mask_path,
            open_browser=False,
        )

        # 4/5) Extract printed GDS and compare (optional extraction)
        logger.info("Step 4/6 and 5/6: extract printed GDS and compare")
        compare_dir = met_dir / "compare"
        printed_gds = met_dir / "printed_from_image.gds"
        printed_mask = met_dir / "printed_mask.png"
        compare_result = None
        if not args.skip_printed_gds:
            design_prior_path = debug_dir / "gds_ingested.png"
            extract_printed_gds_from_warped(
                warped_image_path=warped_path,
                out_gds_path=printed_gds,
                debug_mask_path=printed_mask,
                transform_json_path=transform_path,
                design_prior_mask_path=design_prior_path if design_prior_path.exists() else None,
                layer=101,
            )
            compare_step = max(0.02, float(cfg.thresholds.get("xor_bias_step_nm", 50.0) / 1000.0))
            compare_result = compare_gds_files(
                gds_a=args.gds,
                gds_b=printed_gds,
                out_dir=compare_dir,
                bias_step_um=compare_step,
            )

        # 6) Optional CD/gap metrology
        if args.enable_cd:
            logger.info("Step 6/6: run CD/gap metrology")
            if "/" in args.cd_layer:
                layer_part, datatype_part = args.cd_layer.split("/", maxsplit=1)
                cd_layer = int(layer_part)
                cd_datatype = int(datatype_part)
            else:
                cd_layer = int(args.cd_layer)
                cd_datatype = 0

            _, cd_feature_csv, gap_feature_csv, _, cd_features, cd_gaps = run_measure_cd_cli(
                warped_image_path=warped_path,
                gds_path=args.gds,
                layer=cd_layer,
                datatype=cd_datatype,
                out_csv_path=met_dir / "cd_metrics.csv",
                debug_path=met_dir / "cd_debug.png",
                out_feature_csv_path=met_dir / "cd_feature_metrics.csv",
                out_gap_csv_path=met_dir / "gap_feature_metrics.csv",
                transform_json_path=transform_path,
            )
            confidence_threshold = (
                float(args.measurement_confidence_threshold)
                if args.measurement_confidence_threshold is not None
                else float(cfg.thresholds.get("measurement_confidence_threshold", 0.45))
            )
            confidence_threshold = float(np.clip(confidence_threshold, 0.0, 1.0))
            excluded_measurements_csv = met_dir / "excluded_measurements.csv"
            with excluded_measurements_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["measurement_type", "id", "confidence_score", "reason"])
                for f in cd_features:
                    if float(f.confidence_score) < confidence_threshold:
                        writer.writerow(
                            ["feature", f.feature_id, f"{f.confidence_score:.6f}", "low_confidence"]
                        )
                for g in cd_gaps:
                    if float(g.confidence_score) < confidence_threshold:
                        writer.writerow(
                            ["gap", g.gap_id, f"{g.confidence_score:.6f}", "low_confidence"]
                        )
            write_metrics_metadata(excluded_measurements_csv, metric_scope="per_feature")

            kept_cd_features = [
                f for f in cd_features if float(f.confidence_score) >= confidence_threshold
            ]
            kept_cd_gaps = [g for g in cd_gaps if float(g.confidence_score) >= confidence_threshold]
            fiducial_cd_features: list = []
            fiducial_cd_gaps: list = []
            if exclusion_mask is not None:
                device_cd_features = []
                for feature in kept_cd_features:
                    if point_in_exclusion(
                        feature.center_um, exclusion_mask, bbox_um, pixel_size_um
                    ):
                        fiducial_cd_features.append(feature)
                    else:
                        device_cd_features.append(feature)
                kept_cd_features = device_cd_features
                feature_by_id = {feature.feature_id: feature for feature in cd_features}
                device_cd_gaps = []
                for gap in kept_cd_gaps:
                    feature_a = feature_by_id.get(gap.feature_a)
                    feature_b = feature_by_id.get(gap.feature_b)
                    if gap_touches_exclusion(
                        None if feature_a is None else feature_a.center_um,
                        None if feature_b is None else feature_b.center_um,
                        exclusion_mask,
                        bbox_um,
                        pixel_size_um,
                    ):
                        fiducial_cd_gaps.append(gap)
                    else:
                        device_cd_gaps.append(gap)
                kept_cd_gaps = device_cd_gaps
                write_cd_feature_metrics_csv(met_dir / "cd_feature_metrics.csv", kept_cd_features)
                write_gap_feature_metrics_csv(met_dir / "gap_feature_metrics.csv", kept_cd_gaps)
                write_cd_metrics_csv(met_dir / "cd_metrics.csv", kept_cd_features, kept_cd_gaps)
                if fiducial_cd_features:
                    write_per_feature_metrics_csv(
                        met_dir / "fiducial_cd_metrics.csv",
                        feature_measurements=fiducial_cd_features,
                    )
                if fiducial_cd_gaps:
                    write_per_feature_metrics_csv(
                        met_dir / "fiducial_gap_metrics.csv",
                        gap_measurements=fiducial_cd_gaps,
                    )
            confidence_summary_csv = met_dir / "measurement_confidence_summary.csv"
            with confidence_summary_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["metric", "value"])
                writer.writerow(["confidence_threshold", f"{confidence_threshold:.6f}"])
                writer.writerow(["feature_total", f"{len(cd_features)}"])
                writer.writerow(["feature_kept", f"{len(kept_cd_features)}"])
                writer.writerow(["feature_excluded", f"{len(cd_features) - len(kept_cd_features)}"])
                writer.writerow(["gap_total", f"{len(cd_gaps)}"])
                writer.writerow(["gap_kept", f"{len(kept_cd_gaps)}"])
                writer.writerow(
                    [
                        "gap_excluded",
                        f"{len(cd_gaps) - len(kept_cd_gaps) - len(fiducial_cd_gaps)}",
                    ]
                )
                writer.writerow(["feature_fiducial_controls", f"{len(fiducial_cd_features)}"])
                writer.writerow(["gap_fiducial_controls", f"{len(fiducial_cd_gaps)}"])
                writer.writerow(
                    [
                        "feature_confidence_mean",
                        f"{(float(np.mean([f.confidence_score for f in cd_features])) if cd_features else 0.0):.6f}",
                    ]
                )
                writer.writerow(
                    [
                        "gap_confidence_mean",
                        f"{(float(np.mean([g.confidence_score for g in cd_gaps])) if cd_gaps else 0.0):.6f}",
                    ]
                )
            write_metrics_metadata(confidence_summary_csv, metric_scope="global")
            if kept_cd_features:
                feature_points = np.asarray(
                    [f.center_um for f in kept_cd_features], dtype=np.float64
                )
                feature_bias = np.asarray(
                    [f.width_bias_um for f in kept_cd_features], dtype=np.float64
                )
                local_cd_map = write_local_map_from_points(
                    points_um=feature_points,
                    values=feature_bias,
                    bbox_um=bbox_full_um,
                    tile_um=local_map_tile_um,
                    out_csv=met_dir / "local_cd_bias_map.csv",
                    out_png=met_dir / "local_cd_bias_map.png",
                    metric_name="cd_bias_um",
                    title="Local CD Bias (um)",
                )
            else:
                local_cd_map = None

            if kept_cd_gaps and kept_cd_features:
                center_by_id = {
                    f.feature_id: np.asarray(f.center_um, dtype=np.float64)
                    for f in kept_cd_features
                }
                gap_points: list[np.ndarray] = []
                gap_bias: list[float] = []
                for gap in kept_cd_gaps:
                    pa = center_by_id.get(gap.feature_a)
                    pb = center_by_id.get(gap.feature_b)
                    if pa is None or pb is None:
                        continue
                    gap_points.append(0.5 * (pa + pb))
                    gap_bias.append(float(gap.gap_bias_um))
                if gap_points:
                    local_gap_map = write_local_map_from_points(
                        points_um=np.asarray(gap_points, dtype=np.float64),
                        values=np.asarray(gap_bias, dtype=np.float64),
                        bbox_um=bbox_full_um,
                        tile_um=local_map_tile_um,
                        out_csv=met_dir / "local_gap_bias_map.csv",
                        out_png=met_dir / "local_gap_bias_map.png",
                        metric_name="gap_bias_um",
                        title="Local Gap Bias (um)",
                    )
                else:
                    local_gap_map = None
            else:
                local_gap_map = None

            # Refresh report with confidence summary available after CD/gap step.
            generate_qc_report(
                image_path=overlay_preproc_path,
                gds_path=args.gds,
                transform_path=transform_full_path,
                out_html=qc_report,
                warped_image_path=warped_full_path,
                edge_strength_quantile=args.edge_strength_quantile,
                edge_min_component_area_px=args.edge_min_component_area_px,
                confidence_summary_path=confidence_summary_csv,
                edges_path=edges_mask_path,
                open_browser=False,
            )

        # ------------------------------------------------------------------ #
        # Aggregate fabrication metrics and write summary outputs             #
        # ------------------------------------------------------------------ #
        logger.info("Aggregating fabrication metrics")
        _printed_mask_arr = None
        metrics_design_mask = design_full_raster.mask
        metrics_bbox = bbox_full_um
        metrics_warped = warped_full.warped_image
        if not args.skip_printed_gds and printed_gds.exists():
            printed_polys = read_gds_polygons(printed_gds)
            printed_full = rasterize_polygons_cached(
                printed_polys,
                pixel_size_um=pixel_size_um,
                bbox_um=bbox_full_um,
                cache_dir=debug_dir / ".cache_raster",
                cache_tag=f"{printed_gds}:{bbox_full_um}:{pixel_size_um}:printed_full",
            )
            _printed_mask_arr = (printed_full.mask > 0).astype(np.uint8) * 255
        elif not args.skip_printed_gds:
            _pm_path = met_dir / "printed_mask.png"
            if _pm_path.exists():
                _printed_mask_arr = cv2.imread(str(_pm_path), cv2.IMREAD_GRAYSCALE)
                metrics_design_mask = design_overlay_raster.mask
                metrics_bbox = bbox_um
                metrics_warped = warped.warped_image

        _cd_feats = kept_cd_features if args.enable_cd else None
        _cd_gaps_kept = kept_cd_gaps if args.enable_cd else None

        logger.info("Measuring fab rules: min thickness, gap, radius, and area")
        fab_rules_dir = met_dir / "fab_rules"
        fab_design_mask = metrics_design_mask
        fab_printed_mask = _printed_mask_arr
        fab_bbox = metrics_bbox
        printed_mask_path = met_dir / "printed_mask.png"
        if printed_mask_path.exists():
            printed_mask_image = cv2.imread(str(printed_mask_path), cv2.IMREAD_GRAYSCALE)
            if (
                printed_mask_image is not None
                and printed_mask_image.shape == design_overlay_raster.mask.shape
            ):
                fab_design_mask = design_overlay_raster.mask
                fab_printed_mask = printed_mask_image
                fab_bbox = bbox_um
        fab_exclusion = exclusion_mask
        if fab_exclusion is not None and fab_design_mask.shape != fab_exclusion.shape:
            fab_exclusion = None
        fab_rule_result = measure_fab_rules(
            design_mask=fab_design_mask,
            pixel_size_um=pixel_size_um,
            bbox_um=fab_bbox,
            printed_mask=fab_printed_mask,
            exclusion_mask=fab_exclusion,
        )
        fiducial_control_rows: list[dict[str, float | str]] = []
        if fiducial_regions is not None and fab_design_mask.shape == exclusion_mask.shape:
            fiducial_control_rows = measure_fiducial_controls(
                fab_design_mask,
                fab_printed_mask,
                fiducial_regions.boxes_px,
                fiducial_regions.ids,
                pixel_size_um,
            )
            write_fiducial_controls_csv(
                fab_rules_dir / "fiducial_controls.csv",
                fiducial_control_rows,
            )
        fab_rule_paths = write_fab_rule_outputs(
            fab_rule_result,
            fab_rules_dir,
            fab_bbox,
        )
        logger.info("Fab-rule summary: %s", fab_rule_paths["summary"])

        fab_metrics = compute_metrics(
            warped_image=metrics_warped,
            design_mask=metrics_design_mask,
            pixel_size_um=pixel_size_um,
            bbox_um=metrics_bbox,
            printed_mask=_printed_mask_arr,
            feature_measurements=_cd_feats,
            gap_measurements=_cd_gaps_kept,
            gds_compare_result=compare_result,
            edge_distance_summary=edge_distance.summary,
            fab_rules=fab_rule_result,
        )
        if compare_result is not None:
            fab_metrics.iou_with_fiducials = float(compare_result.iou)
        if compare_result is not None and fiducial_regions is not None and printed_gds.exists():
            device_iou, device_dice, device_xor = _gds_overlap_excluding_boxes(
                Path(args.gds),
                printed_gds,
                _boxes_px_to_um(fiducial_regions.boxes_px, bbox_um, pixel_size_um),
                pixel_size_um,
            )
            fab_metrics.iou = device_iou
            fab_metrics.dice = device_dice
            fab_metrics.xor_area_um2 = device_xor
        if fab_printed_mask is not None and fab_exclusion is not None:
            design_bin = (np.asarray(fab_design_mask) > 0).astype(np.uint8)
            print_bin = (np.asarray(fab_printed_mask) > 0).astype(np.uint8)
            fab_metrics.fiducial_iou = _mask_iou(
                design_bin * fab_exclusion,
                print_bin * fab_exclusion,
            )
        if fiducial_control_rows:
            thick = [
                float(row["print_min_thickness_um"])
                for row in fiducial_control_rows
                if "print_min_thickness_um" in row
                and np.isfinite(float(row["print_min_thickness_um"]))
            ]
            if thick:
                fab_metrics.fiducial_min_thickness_um = float(np.min(thick))
        fab_metrics.fiducial_overlay_median_um = fiducial_overlay_median_um

        metrics_summary_csv = out_dir / "metrics_summary.csv"
        write_metrics_csv(metrics_summary_csv, fab_metrics)
        logger.info("Metrics summary: %s", metrics_summary_csv)

        metrics_per_feature_csv = out_dir / "metrics_per_feature.csv"
        write_per_feature_metrics_csv(
            metrics_per_feature_csv,
            feature_measurements=_cd_feats,
            gap_measurements=_cd_gaps_kept,
        )
        logger.info("Per-feature metrics: %s", metrics_per_feature_csv)

        qc_overlay_path = qc_dir / "qc_overlay.png"
        write_overlay_image(
            path=qc_overlay_path,
            warped_image=warped_full.warped_image,
            polygons_um=ingested_polys,
            bbox_um=bbox_full_um,
            pixel_size_um=pixel_size_um,
            feature_measurements=_cd_feats,
            overlay_median_um=overlay_quality.median_edge_residual_um,
            iou=fab_metrics.iou,
            cd_bias_median_um=fab_metrics.cd_bias_median_um,
        )
        logger.info("QC overlay: %s", qc_overlay_path)

        print(f"Run complete: {out_dir}")
        print(f"transform.json: {transform_path}")
        print(f"transform_full.json: {transform_full_path}")
        print(f"residuals.csv: {residuals_path}")
        print(f"qc_report.html: {qc_report}")
        print(f"gds_ingested.png: {ingested_png}")
        print(f"fiducial_geometry.csv: {geometry_csv}")
        print(f"gds_ingested_with_fiducials.png: {debug_dir / 'gds_ingested_with_fiducials.png'}")
        print(f"warped_to_gds_full.png: {warped_full_path}")
        print(f"warped_edges.png: {edges_mask_path}")
        print(f"gds_edges_overlay.png: {edges_overlay_path}")
        print(f"edge_distance_stats.csv: {edge_distance_stats_path}")
        print(f"edge_distance_map.png: {edge_distance_map_path}")
        print(f"edge_distance_signed_um.npy: {edge_distance_raster_path}")
        print(f"local_edge_bias_map.csv: {local_edge_map.csv_path}")
        print(f"local_edge_bias_map.png: {local_edge_map.png_path}")
        print(f"fab_rules_summary.csv: {fab_rule_paths['summary']}")
        print(f"fab_rules_samples.csv: {fab_rule_paths['samples']}")
        if (fab_rules_dir / "fiducial_controls.csv").exists():
            print(f"fiducial_controls.csv: {fab_rules_dir / 'fiducial_controls.csv'}")
        print(f"warped_fiducials_debug.png: {reg_dir / 'warped_fiducials_debug.png'}")
        print(f"warped_fiducials_debug_full.png: {reg_dir / 'warped_fiducials_debug_full.png'}")
        print(f"image_fiducials_debug.png: {reg_dir / 'image_fiducials_debug.png'}")
        if args.fiducials_gds is None:
            print(f"fiducials_gds_auto.csv: {debug_dir / 'fiducials_gds_auto.csv'}")
            print(f"gds_fiducials_auto.png: {debug_dir / 'gds_fiducials_auto.png'}")
        if not args.skip_printed_gds:
            print(f"printed_from_image.gds: {printed_gds}")
            print(f"compare metrics: {compare_dir / 'metrics.csv'}")
        if args.enable_cd:
            print(f"cd_metrics.csv: {met_dir / 'cd_metrics.csv'}")
            print(f"cd_feature_metrics.csv: {cd_feature_csv}")
            print(f"gap_feature_metrics.csv: {gap_feature_csv}")
            if (met_dir / "fiducial_cd_metrics.csv").exists():
                print(f"fiducial_cd_metrics.csv: {met_dir / 'fiducial_cd_metrics.csv'}")
            if (met_dir / "fiducial_gap_metrics.csv").exists():
                print(f"fiducial_gap_metrics.csv: {met_dir / 'fiducial_gap_metrics.csv'}")
            print(f"excluded_measurements.csv: {excluded_measurements_csv}")
            print(f"measurement_confidence_summary.csv: {confidence_summary_csv}")
            if local_cd_map is not None:
                print(f"local_cd_bias_map.csv: {local_cd_map.csv_path}")
                print(f"local_cd_bias_map.png: {local_cd_map.png_path}")
            if local_gap_map is not None:
                print(f"local_gap_bias_map.csv: {local_gap_map.csv_path}")
                print(f"local_gap_bias_map.png: {local_gap_map.png_path}")
        metric_entries = [
            {"path": str(edge_distance_stats_path.relative_to(out_dir)), "scope": "global"},
            {
                "path": str((met_dir / "local_edge_bias_map.csv").relative_to(out_dir)),
                "scope": "per_tile",
            },
            {
                "path": str(fab_rule_paths["summary"].relative_to(out_dir)),
                "scope": "global",
            },
            {
                "path": str(fab_rule_paths["samples"].relative_to(out_dir)),
                "scope": "per_feature",
            },
        ]
        if args.enable_cd:
            metric_entries.extend(
                [
                    {
                        "path": str((met_dir / "cd_metrics.csv").relative_to(out_dir)),
                        "scope": "mixed_global_per_feature",
                    },
                    {
                        "path": str(Path(cd_feature_csv).relative_to(out_dir)),
                        "scope": "per_feature",
                    },
                    {
                        "path": str(Path(gap_feature_csv).relative_to(out_dir)),
                        "scope": "per_feature",
                    },
                    {
                        "path": str(confidence_summary_csv.relative_to(out_dir)),
                        "scope": "global",
                    },
                ]
            )
            if local_cd_map is not None:
                metric_entries.append(
                    {
                        "path": str(Path(local_cd_map.csv_path).relative_to(out_dir)),
                        "scope": "per_tile",
                    }
                )
            if local_gap_map is not None:
                metric_entries.append(
                    {
                        "path": str(Path(local_gap_map.csv_path).relative_to(out_dir)),
                        "scope": "per_tile",
                    }
                )
        if not args.skip_printed_gds:
            metric_entries.extend(
                [
                    {
                        "path": str((compare_dir / "compare_metrics.csv").relative_to(out_dir)),
                        "scope": "global",
                    },
                    {
                        "path": str((compare_dir / "bias_sweep.csv").relative_to(out_dir)),
                        "scope": "global",
                    },
                    {
                        "path": str((compare_dir / "corner_tip_metrics.csv").relative_to(out_dir)),
                        "scope": "per_feature",
                    },
                    {
                        "path": str((compare_dir / "defect_report.csv").relative_to(out_dir)),
                        "scope": "per_feature",
                    },
                ]
            )
        manifest = _write_run_metrics_manifest(out_dir, metric_entries)
        print(f"metrics_metadata.json: {manifest}")
        from optgdsmet.pipeline import write_loop_handoff

        handoff_path = write_loop_handoff(
            out_dir=out_dir,
            image_path=args.image,
            gds_path=args.gds,
            config_path=args.config,
        )
        print(f"loop_handoff.json: {handoff_path}")
        return 0

    if args.command == "gds-rasterize":
        logger.info("Rasterizing GDS polygons")
        layers = _parse_layers_arg(args.layers)
        polygons = read_gds_polygons(args.gds, cell_name=args.cell_name, layers=layers)
        bbox_um = _resolve_raster_bbox(args, polygons)
        raster = rasterize_polygons_cached(
            polygons,
            pixel_size_um=args.pixel_size_um,
            bbox_um=bbox_um,
            cache_dir=args.cache_dir,
            cache_tag=f"{args.gds}:{args.cell_name}:{layers}",
        )

        ensure_parent(args.out)
        if not cv2.imwrite(str(args.out), raster.mask * 255):
            raise ValueError(f"Failed to write mask image: {args.out}")

        meta_path = args.out.with_suffix(".json")
        metadata = {
            "gds_path": str(args.gds),
            "cell_name": args.cell_name,
            "layers": layers,
            "pixel_size_um": args.pixel_size_um,
            "bbox_um": {
                "xmin": bbox_um[0],
                "ymin": bbox_um[1],
                "xmax": bbox_um[2],
                "ymax": bbox_um[3],
            },
            "mask_shape": [int(raster.mask.shape[0]), int(raster.mask.shape[1])],
            "pixel_to_gds_affine": raster.pixel_to_gds_affine.tolist(),
        }
        ensure_parent(meta_path)
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"Wrote raster mask: {args.out}")
        print(f"Wrote raster metadata: {meta_path}")
        return 0

    if args.command == "detect-fiducials":
        image = load_microscope_image(args.image)
        if args.auto_correct_image:
            image = auto_correct_microscope_image(image, preprocessing=PreprocessingConfig()).image
        config = FiducialSpec(
            expected_size_px=args.expected_size_px,
            search_radius_px=args.search_radius_px,
            min_contrast=args.min_contrast,
            min_score=args.min_score,
            max_detections=args.max_detections,
            expected_count=args.expected_count,
            corner_mode=args.corner_mode,
            exclude_bottom_frac=args.exclude_bottom_frac,
        )
        detections = detect_fiducials(image, config=config)

        ensure_parent(args.csv)
        with args.csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["id", "x_px", "y_px", "score", "bbox_x", "bbox_y", "bbox_w", "bbox_h"])
            for index, det in enumerate(detections):
                if config.corner_mode == "tl_bl_br" and len(detections) >= 3 and index < 3:
                    fid_id = ["TL", "BL", "BR"][index]
                else:
                    fid_id = str(index)
                writer.writerow(
                    [
                        fid_id,
                        f"{det.x_px:.4f}",
                        f"{det.y_px:.4f}",
                        f"{det.score:.4f}",
                        det.bbox_px[0],
                        det.bbox_px[1],
                        det.bbox_px[2],
                        det.bbox_px[3],
                    ]
                )

        annotated = annotate_fiducials(image, detections)
        ensure_parent(args.out)
        if not cv2.imwrite(str(args.out), annotated):
            raise ValueError(f"Failed to write annotated image: {args.out}")

        print(f"Detections: {len(detections)}")
        print(f"Wrote annotated image: {args.out}")
        print(f"Wrote detections CSV: {args.csv}")
        return 0

    if args.command == "register":
        logger.info("Registering image to GDS using fiducials")
        image_base = load_microscope_image(args.image)
        image = image_base
        image_overlay = image_base
        preprocess_meta: dict[str, float] = {}
        if args.auto_correct_image:
            preprocessing_cfg = PreprocessingConfig()
            corr = auto_correct_microscope_image(image, preprocessing=preprocessing_cfg)
            image = corr.image
            preprocess_meta = corr.metadata
            overlay_cfg = dataclasses.replace(preprocessing_cfg, enable_flat_field=False)
            overlay_corr = auto_correct_microscope_image(image_base, preprocessing=overlay_cfg)
            image_overlay = overlay_corr.image
        px_table = load_fiducials_csv(args.fiducials_px)
        score_map = _load_fiducial_scores(args.fiducials_px)
        gds_table = load_fiducials_csv(args.fiducials_gds)
        if args.gds is not None:
            polys = read_gds_polygons(args.gds)
            bbox = compute_bbox_from_polygons(polys, margin_um=0.0)
            frac_inside = _fraction_points_in_bbox(gds_table.points, bbox, pad_um=1.0)
            if frac_inside < 0.5:
                logger.warning(
                    "Most fiducials_gds points are outside ingested GDS bbox. "
                    "CSV and GDS may use different coordinate frames (inside_fraction=%.2f).",
                    frac_inside,
                )
        matched = match_fiducials(
            px_table,
            gds_table,
            method=args.match_method,
            gate=args.match_gate,
        )
        matched_image_px = matched.image_px
        if args.local_refine_fiducials:
            refine_window = 121
            matched_image_px = refine_fiducial_centers(
                image=image,
                initial_points_px=matched.image_px,
                window_size_px=refine_window,
            )

        if args.registration_model == "auto":
            fit, selected_model = estimate_registration_auto_model(
                matched_image_px,
                matched.gds_um,
                ids=matched.ids,
                ransac_reproj_threshold_um=args.ransac_threshold_um,
            )
        else:
            fit = estimate_affine_ransac(
                matched_image_px,
                matched.gds_um,
                ids=matched.ids,
                ransac_reproj_threshold_um=args.ransac_threshold_um,
                model=args.registration_model,
            )
            selected_model = args.registration_model
        base_fit = fit
        if args.weighted_refine and matched_image_px.shape[0] <= 3:
            logger.warning(
                "Skipping --weighted-refine for %d fiducials (requires >3 for stability).",
                matched_image_px.shape[0],
            )
        elif args.weighted_refine:
            weights = np.array(
                [max(0.1, score_map.get(fid, 0.5)) for fid in matched.ids], dtype=np.float64
            )
            refined_fit = refine_transform_weighted(
                matched_image_px,
                matched.gds_um,
                initial_transform_px_to_um=base_fit.transform_px_to_um,
                weights=weights,
                model=selected_model,
                huber_scale_um=args.ransac_threshold_um,
                ids=matched.ids,
            )
            corners_before = _map_image_corners_um(
                (image_overlay.shape[0], image_overlay.shape[1]), base_fit.transform_px_to_um
            )
            corners_after = _map_image_corners_um(
                (image_overlay.shape[0], image_overlay.shape[1]), refined_fit.transform_px_to_um
            )
            area_before = _polygon_signed_area(corners_before)
            area_after = _polygon_signed_area(corners_after)
            corner_shift_um = float(np.mean(np.linalg.norm(corners_after - corners_before, axis=1)))
            if (
                area_before * area_after <= 0.0
                or corner_shift_um > 25.0
                or refined_fit.residuals.rms_um > base_fit.residuals.rms_um
            ):
                logger.warning(
                    "Rejecting weighted refinement (chirality/shift/rms guard): area_before=%.3f area_after=%.3f corner_shift=%.3f um rms_before=%.4f rms_after=%.4f",
                    area_before,
                    area_after,
                    corner_shift_um,
                    base_fit.residuals.rms_um,
                    refined_fit.residuals.rms_um,
                )
                fit = base_fit
            else:
                fit = refined_fit
        logger.info("Registration model used: %s", selected_model)
        inlier_idx, outlier_idx = split_inlier_outlier_indices(fit.inlier_mask)
        pixel_size_um = (
            args.output_pixel_size_um
            if args.output_pixel_size_um is not None
            else estimate_pixel_size_um(fit.transform_px_to_um)
        )
        if args.gds is not None:
            design_polys = read_gds_polygons(args.gds)
            bbox_um = compute_bbox_from_polygons(design_polys, margin_um=args.bbox_margin_um)
        else:
            bbox_um = compute_bbox_from_gds_points(matched.gds_um, margin_um=args.bbox_margin_um)

        if args.ecc_refine:
            if args.gds is None:
                raise ValueError("--gds is required when --ecc-refine is enabled.")
            logger.info("Applying ECC refinement")
            design_polys = read_gds_polygons(args.gds)
            design_raster = rasterize_polygons_cached(
                design_polys,
                pixel_size_um=pixel_size_um,
                bbox_um=bbox_um,
                cache_dir=Path(args.out_dir) / ".cache_raster",
                cache_tag=f"{args.gds}:{bbox_um}:{pixel_size_um}",
            )
            refined_transform, ecc_cc = refine_affine_with_ecc(
                image=image,
                transform_px_to_um=fit.transform_px_to_um,
                design_mask_gds_frame=design_raster.mask * 255,
                bbox_um=bbox_um,
                pixel_size_um=pixel_size_um,
                number_of_iterations=args.ecc_iterations,
            )
            fit = fit.__class__(
                transform_px_to_um=refined_transform,
                inlier_mask=fit.inlier_mask,
                residuals=fit.residuals,
            )
            logger.info(
                "ECC correlation coefficient: %.6f", ecc_cc if np.isfinite(ecc_cc) else float("nan")
            )

        warped = warp_image_to_gds(
            image_overlay, fit.transform_px_to_um, bbox_um=bbox_um, pixel_size_um=pixel_size_um
        )

        out_dir = args.out_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        transform_path = out_dir / "transform.json"
        residuals_path = out_dir / "residuals.csv"
        warped_path = out_dir / "warped_to_gds.png"
        residual_plot_path = out_dir / "residuals_quiver.png"

        transform_payload = {
            "transform_px_to_um": fit.transform_px_to_um.tolist(),
            "linear_2x2": fit.transform_px_to_um[:2, :2].tolist(),
            "offset_um": fit.transform_px_to_um[:2, 2].tolist(),
            "rms_um": fit.residuals.rms_um,
            "rms_inliers_um": float(fit.residuals.rms_inliers_um),
            "inlier_count": int(np.sum(fit.inlier_mask)),
            "num_points": int(len(matched.ids)),
            "registration_model": selected_model,
            "weighted_refine": bool(args.weighted_refine),
            "pixel_size_um": float(pixel_size_um),
            "bbox_um": {
                "xmin": bbox_um[0],
                "ymin": bbox_um[1],
                "xmax": bbox_um[2],
                "ymax": bbox_um[3],
            },
        }
        transform_path.write_text(json.dumps(transform_payload, indent=2), encoding="utf-8")

        with residuals_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "id",
                    "image_x_px",
                    "image_y_px",
                    "nominal_x_um",
                    "nominal_y_um",
                    "predicted_x_um",
                    "predicted_y_um",
                    "residual_x_um",
                    "residual_y_um",
                    "residual_norm_um",
                    "inlier",
                ]
            )
            for i, fid in enumerate(matched.ids):
                rx = float(fit.residuals.residuals_um[i, 0])
                ry = float(fit.residuals.residuals_um[i, 1])
                writer.writerow(
                    [
                        fid,
                        f"{matched_image_px[i, 0]:.6f}",
                        f"{matched_image_px[i, 1]:.6f}",
                        f"{matched.gds_um[i, 0]:.6f}",
                        f"{matched.gds_um[i, 1]:.6f}",
                        f"{fit.residuals.predicted_um[i, 0]:.6f}",
                        f"{fit.residuals.predicted_um[i, 1]:.6f}",
                        f"{rx:.6f}",
                        f"{ry:.6f}",
                        f"{np.hypot(rx, ry):.6f}",
                        int(fit.inlier_mask[i]),
                    ]
                )

        excluded_path = (
            args.excluded_out
            if args.excluded_out is not None
            else out_dir / "fiducials_excluded.csv"
        )
        with Path(excluded_path).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["id", "image_x_px", "image_y_px", "nominal_x_um", "nominal_y_um"])
            for i in outlier_idx:
                writer.writerow(
                    [
                        matched.ids[i],
                        f"{matched_image_px[i, 0]:.6f}",
                        f"{matched_image_px[i, 1]:.6f}",
                        f"{matched.gds_um[i, 0]:.6f}",
                        f"{matched.gds_um[i, 1]:.6f}",
                    ]
                )

        if preprocess_meta:
            (out_dir / "image_preprocess_metadata.json").write_text(
                json.dumps(preprocess_meta, indent=2),
                encoding="utf-8",
            )
            overlay_preproc_path = out_dir / "image_overlay_preprocessed.png"
            if not cv2.imwrite(str(overlay_preproc_path), image_overlay):
                raise ValueError(
                    f"Failed to write overlay-preprocessed image: {overlay_preproc_path}"
                )

        if not cv2.imwrite(str(warped_path), warped.warped_image):
            raise ValueError(f"Failed to write warped image: {warped_path}")

        _save_residual_quiver(
            residual_plot_path,
            nominal_um=matched.gds_um,
            residual_um=fit.residuals.residuals_um,
            inlier_mask=fit.inlier_mask,
            rms_um=fit.residuals.rms_um,
        )

        print(f"Wrote transform: {transform_path}")
        print(f"Wrote residuals: {residuals_path}")
        print(f"Wrote warped image: {warped_path}")
        print(f"Wrote residual plot: {residual_plot_path}")
        print(f"Wrote excluded fiducials: {excluded_path}")
        print(f"Inliers: {len(inlier_idx)} Outliers: {len(outlier_idx)}")
        print(f"RMS residual: {fit.residuals.rms_um:.4f} um")
        return 0

    if args.command == "qc-report":
        layers = _parse_layers_arg(args.layers)
        report_path = generate_qc_report(
            image_path=args.image,
            gds_path=args.gds,
            transform_path=args.transform,
            out_html=args.out,
            cell_name=args.cell_name,
            layers=layers,
            edge_strength_quantile=args.edge_strength_quantile,
            edge_min_component_area_px=args.edge_min_component_area_px,
            edge_max_design_distance_um=args.edge_max_design_distance_um,
            open_browser=not args.no_open,
        )
        print(f"Wrote QC report: {report_path}")
        return 0

    if args.command == "extract-printed-gds":
        out_gds, mask, polygons_um = extract_printed_gds_from_warped(
            warped_image_path=args.warped_image,
            out_gds_path=args.out,
            debug_mask_path=args.debug,
            transform_json_path=args.transform_json,
            design_prior_mask_path=args.design_prior_mask,
            layer=args.layer,
            min_component_area_px=args.min_component_area_px,
            min_polygon_area_px=args.min_polygon_area_px,
            simplify_tolerance_px=args.simplify_tolerance_px,
        )
        print(f"Wrote printed GDS: {out_gds}")
        if args.debug is not None:
            print(f"Wrote debug mask: {args.debug}")
        print(f"Extracted polygons: {len(polygons_um)}")
        print(f"Mask foreground pixels: {int(np.sum(mask > 0))}")
        return 0

    if args.command == "gds-compare":
        layers_a = _parse_layers_arg(args.layers_a)
        layers_b = _parse_layers_arg(args.layers_b)
        result = compare_gds_files(
            gds_a=args.gds_a,
            gds_b=args.gds_b,
            out_dir=args.out,
            cell_name_a=args.cell_name_a,
            cell_name_b=args.cell_name_b,
            layers_a=layers_a,
            layers_b=layers_b,
            bias_min_um=args.bias_min_um,
            bias_max_um=args.bias_max_um,
            bias_step_um=args.bias_step_um,
            xor_layer=args.xor_layer,
            local_bias_tile_um=args.local_bias_tile_um,
        )
        print(f"Wrote metrics: {result.metrics_csv}")
        print(f"Wrote compare metrics: {result.compare_metrics_csv}")
        print(f"Wrote bias sweep CSV: {result.bias_sweep_csv}")
        if result.corner_tip_metrics_csv is not None:
            print(f"Wrote corner/tip metrics: {result.corner_tip_metrics_csv}")
        if result.corner_tip_debug_plot is not None:
            print(f"Wrote corner/tip debug plot: {result.corner_tip_debug_plot}")
        if result.defect_report_csv is not None:
            print(f"Wrote defect report: {result.defect_report_csv}")
        if result.defect_debug_plot is not None:
            print(f"Wrote defect debug plot: {result.defect_debug_plot}")
        print(f"Wrote XOR GDS: {Path(args.out) / 'xor_result.gds'}")
        print(f"Wrote bias plot: {Path(args.out) / 'xor_vs_bias.png'}")
        print(f"XOR area (um^2): {result.xor_area_um2:.6f}")
        print(f"XOR area fraction: {result.xor_area_fraction:.6f}")
        print(f"IoU: {result.iou:.6f}")
        print(f"Dice: {result.dice:.6f}")
        print(f"Best-fit bias (um): {result.best_fit_bias_um:.6f}")
        if result.local_bias_csv is not None:
            print(f"Wrote local bias CSV: {result.local_bias_csv}")
        if result.local_bias_plot is not None:
            print(f"Wrote local bias map: {result.local_bias_plot}")
        return 0

    if args.command == "measure-cd":
        if "/" in args.layer:
            layer_part, datatype_part = args.layer.split("/", maxsplit=1)
            layer = int(layer_part)
            datatype = int(datatype_part)
        else:
            layer = int(args.layer)
            datatype = 0

        csv_path, feature_csv_path, gap_csv_path, dbg_path, features, gaps = run_measure_cd_cli(
            warped_image_path=args.warped_image,
            gds_path=args.gds,
            layer=layer,
            datatype=datatype,
            out_csv_path=args.out,
            debug_path=args.debug,
            transform_json_path=args.transform_json,
            cell_name=args.cell_name,
        )
        print(f"Wrote CD metrics: {csv_path}")
        print(f"Wrote CD feature metrics: {feature_csv_path}")
        print(f"Wrote gap feature metrics: {gap_csv_path}")
        print(f"Wrote debug image: {dbg_path}")
        print(f"Measured features: {len(features)}")
        print(f"Measured gaps: {len(gaps)}")
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2
