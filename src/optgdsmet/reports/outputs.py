"""Output artifact generation – metrics CSV and overlay image writers."""

from __future__ import annotations

import csv
import dataclasses
import math
from pathlib import Path

import cv2
import numpy as np

from optgdsmet.geometry.frame import GdsFrame
from optgdsmet.metrology.metrics import FabricationMetrics, IslandHoleFidelity
from optgdsmet.reports.annotate import append_review_footer, display_pixel_size_um, format_metric

# ── Helpers ───────────────────────────────────────────────────────────────────


def _fmt(value: object) -> str:
    """Format a metric value for CSV output."""
    if isinstance(value, float):
        return "nan" if math.isnan(value) else f"{value:.6f}"
    if isinstance(value, bool):
        return str(int(value))
    return str(value)


# ── Summary metrics CSV ───────────────────────────────────────────────────────


def write_metrics_csv(path: Path, metrics: FabricationMetrics) -> None:
    """Write :class:`FabricationMetrics` summary to a two-column CSV file.

    Columns: ``metric_name``, ``value``.  One row per scalar metric field.
    The ``island_hole_details`` per-feature list is written to a separate
    sidecar file ``<path.stem>_island_hole<path.suffix>``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Scalar fields only – exclude the per-feature list.
    rows: list[tuple[str, str]] = []
    for f in dataclasses.fields(metrics):
        val = getattr(metrics, f.name)
        if isinstance(val, list):
            continue
        rows.append((f.name, _fmt(val)))

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric_name", "value"])
        writer.writerows(rows)

    # Sidecar: per-feature island/hole CSV.
    if metrics.island_hole_details:
        detail_path = path.with_name(path.stem + "_island_hole" + path.suffix)
        _write_island_hole_csv(detail_path, metrics.island_hole_details)


def _write_island_hole_csv(path: Path, details: list[IslandHoleFidelity]) -> None:
    """Write per-feature island/hole fidelity to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not details:
        return
    fieldnames = [f.name for f in dataclasses.fields(IslandHoleFidelity)]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for fid in details:
            writer.writerow({f: _fmt(getattr(fid, f)) for f in fieldnames})


# ── Per-feature metrics CSV ───────────────────────────────────────────────────


def write_per_feature_metrics_csv(
    path: Path,
    feature_measurements: list | None = None,
    gap_measurements: list | None = None,
) -> None:
    """Write per-feature CD and gap measurements to a flat CSV.

    Each row corresponds to one :class:`~optgdsmet.metrology.edge_cd.FeatureMeasurement`
    or :class:`~optgdsmet.metrology.edge_cd.GapMeasurement`.

    Columns (CD features): feature_type, feature_id, design_width_um,
    measured_width_mean_um, width_bias_um, measured_width_std_um,
    num_samples, length_um, confidence_score, center_x_um, center_y_um.

    Columns (gaps): feature_type, gap_id, feature_a, feature_b,
    design_gap_um, measured_gap_um, gap_bias_um, confidence_score.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []

    if feature_measurements:
        for m in feature_measurements:
            rows.append(
                {
                    "feature_type": "cd",
                    "id": str(m.feature_id),
                    "design_value_um": _fmt(m.design_width_um),
                    "measured_value_um": _fmt(m.measured_width_mean_um),
                    "bias_um": _fmt(m.width_bias_um),
                    "std_um": _fmt(m.measured_width_std_um),
                    "num_samples": str(m.num_samples),
                    "length_um": _fmt(m.length_um),
                    "confidence_score": _fmt(m.confidence_score),
                    "center_x_um": _fmt(m.center_um[0]),
                    "center_y_um": _fmt(m.center_um[1]),
                    "feature_class": str(m.feature_class),
                }
            )

    if gap_measurements:
        for m in gap_measurements:
            rows.append(
                {
                    "feature_type": "gap",
                    "id": str(m.gap_id),
                    "design_value_um": _fmt(m.design_gap_um),
                    "measured_value_um": _fmt(m.measured_gap_um),
                    "bias_um": _fmt(m.gap_bias_um),
                    "std_um": "nan",
                    "num_samples": "",
                    "length_um": "nan",
                    "confidence_score": _fmt(m.confidence_score),
                    "center_x_um": "nan",
                    "center_y_um": "nan",
                    "feature_class": "gap",
                }
            )

    if not rows:
        return

    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ── QC overlay image ──────────────────────────────────────────────────────────


def write_overlay_image(
    path: Path,
    warped_image: np.ndarray,
    polygons_um: list[np.ndarray],
    bbox_um: tuple[float, float, float, float],
    pixel_size_um: float,
    feature_measurements: list | None = None,
    tolerance_um: float = 0.05,
    max_side_px: int = 1400,
    overlay_median_um: float | None = None,
    iou: float | None = None,
    cd_bias_median_um: float | None = None,
) -> None:
    """Write a colour QC overlay of GDS contours on the warped SEM image.

    GDS polygon outlines are drawn colour-coded:
    - Yellow: no CD measurement for that polygon
    - Green : measured CD is within +/- ``tolerance_um``
    - Orange: measured CD is outside ``tolerance_um``

    Parameters
    ----------
    path:
        Output PNG path.
    warped_image:
        Warped SEM image in GDS pixel frame.
    polygons_um:
        GDS polygon vertices in microns.
    bbox_um:
        (xmin, ymin, xmax, ymax) bounding box used for coordinate conversion.
    pixel_size_um:
        Pixel size for coordinate conversion.
    feature_measurements:
        Optional list of :class:`~optgdsmet.metrology.edge_cd.FeatureMeasurement`
        for colour-coding contours by CD tolerance.
    tolerance_um:
        Absolute CD bias tolerance in µm for colour-coding.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if warped_image.ndim == 2:
        canvas = cv2.cvtColor(warped_image, cv2.COLOR_GRAY2BGR)
    elif warped_image.ndim == 3 and warped_image.shape[2] == 3:
        canvas = warped_image.copy()
    elif warped_image.ndim == 3 and warped_image.shape[2] == 4:
        canvas = cv2.cvtColor(warped_image, cv2.COLOR_BGRA2BGR)
    else:
        raise ValueError("warped_image must be 2D grayscale or 3/4-channel")

    frame = GdsFrame(bbox_um=bbox_um, pixel_size_um=pixel_size_um)

    # Build per-polygon colour mapping using CD bias if available.
    has_cd = bool(feature_measurements)
    color_default = (0, 255, 255)  # cyan = no CD data
    color_pass = (0, 200, 0)  # green = within tolerance
    color_fail = (0, 140, 255)  # orange = outside tolerance

    for poly in polygons_um:
        contour = frame.polygon_um_to_contour(poly)
        if contour.shape[0] < 2:
            continue
        color = color_default
        if has_cd:
            # Find the best-matching measurement by polygon centroid proximity.
            poly_cx = float(np.mean(poly[:, 0]))
            poly_cy = float(np.mean(poly[:, 1]))
            best_dist = float("inf")
            best_bias = float("nan")
            for m in feature_measurements:  # type: ignore[union-attr]
                cx, cy = m.center_um
                d = math.hypot(cx - poly_cx, cy - poly_cy)
                if d < best_dist:
                    best_dist = d
                    best_bias = m.width_bias_um
            if math.isfinite(best_bias):
                color = color_pass if abs(best_bias) <= tolerance_um else color_fail

        cv2.polylines(
            canvas, [contour], isClosed=True, color=color, thickness=1, lineType=cv2.LINE_AA
        )

    height, width = canvas.shape[:2]
    display_pixel_um = float(pixel_size_um)
    longest = max(height, width)
    if max_side_px > 0 and longest > max_side_px:
        scale = float(max_side_px) / float(longest)
        canvas = cv2.resize(
            canvas,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        display_pixel_um = display_pixel_size_um(pixel_size_um, width, canvas.shape[1])

    if has_cd:
        legend = [
            (color_default, "no CD"),
            (color_pass, "CD within tol"),
            (color_fail, "CD outside tol"),
        ]
    else:
        legend = [(color_default, "design contour")]
    metrics = [
        line
        for line in (
            format_metric("overlay", overlay_median_um, "um"),
            format_metric("IoU", iou),
            format_metric("CD bias", cd_bias_median_um, "um"),
        )
        if line is not None
    ]
    canvas = append_review_footer(
        canvas,
        pixel_size_um=display_pixel_um,
        legend=legend,
        metrics=metrics,
    )

    if not cv2.imwrite(str(path), canvas):
        raise ValueError(f"Failed to write overlay image: {path}")
