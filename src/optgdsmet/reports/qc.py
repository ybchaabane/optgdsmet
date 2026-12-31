"""Quality-control overlay and report generation."""

from __future__ import annotations

import csv
import json
import os
import subprocess
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from optgdsmet.gds.layout import read_gds_polygons
from optgdsmet.geometry.frame import GdsFrame
from optgdsmet.io.files import ensure_parent
from optgdsmet.registration.alignment import warp_image_to_gds


@dataclass(frozen=True)
class TransformMetadata:
    """Serialized registration metadata used for QC rendering."""

    transform_px_to_um: np.ndarray
    bbox_um: tuple[float, float, float, float]
    pixel_size_um: float


def load_transform_metadata(path: str | Path) -> TransformMetadata:
    """Load transform JSON emitted by the register command."""
    transform_path = Path(path)
    payload = json.loads(transform_path.read_text(encoding="utf-8"))

    matrix = np.asarray(payload["transform_px_to_um"], dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError("transform_px_to_um must be a 3x3 matrix in transform JSON")

    frame = GdsFrame.from_transform_json(transform_path)

    return TransformMetadata(transform_px_to_um=matrix, bbox_um=frame.bbox_um, pixel_size_um=frame.pixel_size_um)


def _as_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image.copy()
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    raise ValueError("Unsupported image format for visualization")


def _gds_polygons_to_warp_pixels(
    polygons_um: list[np.ndarray], bbox_um: tuple[float, float, float, float], pixel_size_um: float
) -> list[np.ndarray]:
    frame = GdsFrame(bbox_um=bbox_um, pixel_size_um=pixel_size_um)
    contours: list[np.ndarray] = []

    for poly in polygons_um:
        contour = frame.polygon_um_to_contour(poly)
        if contour.shape[0] >= 2:
            contours.append(contour)
    return contours


def overlay_gds_on_warped(
    warped_image: np.ndarray,
    polygons_um: list[np.ndarray],
    bbox_um: tuple[float, float, float, float],
    pixel_size_um: float,
) -> np.ndarray:
    """Render GDS polygon outlines onto a warped-to-GDS image."""
    overlay = _as_bgr(warped_image)
    contours = _gds_polygons_to_warp_pixels(polygons_um, bbox_um=bbox_um, pixel_size_um=pixel_size_um)
    if contours:
        cv2.polylines(overlay, contours, isClosed=True, color=(0, 255, 255), thickness=1, lineType=cv2.LINE_AA)
    return overlay


def detect_microscope_edges(
    warped_image: np.ndarray,
    edge_strength_quantile: float = 0.70,
    min_component_area_px: int = 40,
    design_mask: np.ndarray | None = None,
    max_design_distance_px: float | None = None,
) -> np.ndarray:
    """Detect microscope edges in warped GDS frame with robust multi-scale filtering."""
    gray = warped_image
    if gray.ndim == 3 and gray.shape[2] in {3, 4}:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY if gray.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
    if gray.ndim != 2:
        raise ValueError("warped_image must be a grayscale or BGR/BGRA image")
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)

    if not (0.0 < edge_strength_quantile < 1.0):
        raise ValueError("edge_strength_quantile must be in (0, 1)")
    if min_component_area_px < 1:
        raise ValueError("min_component_area_px must be >= 1")
    if max_design_distance_px is not None and design_mask is None:
        raise ValueError("design_mask is required when max_design_distance_px is set")
    if max_design_distance_px is not None and max_design_distance_px <= 0.0:
        raise ValueError("max_design_distance_px must be > 0 when provided")
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    design_dist_to_boundary_px: np.ndarray | None = None
    if design_mask is not None:
        design = design_mask
        if design.ndim == 3:
            design = cv2.cvtColor(design, cv2.COLOR_BGR2GRAY if design.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
        if design.shape != gray.shape:
            raise ValueError("design_mask must have the same shape as warped_image")
        design_bin = (design > 0).astype(np.uint8)
        boundary = cv2.morphologyEx((design_bin * 255).astype(np.uint8), cv2.MORPH_GRADIENT, close_kernel)
        if int(np.count_nonzero(boundary)) == 0:
            eroded = cv2.erode(design_bin, close_kernel, iterations=1)
            boundary = ((design_bin > 0) & (eroded == 0)).astype(np.uint8) * 255
        if int(np.count_nonzero(boundary)) > 0:
            design_dist_to_boundary_px = cv2.distanceTransform((boundary == 0).astype(np.uint8), cv2.DIST_L2, 3)

    # Normalize local contrast first so one threshold policy can handle
    # illumination gradients and flat-field drift more robustly.
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    normalized = clahe.apply(gray)

    # Multi-scale Canny captures both fine and wider transitions.
    edge_scales: tuple[tuple[int, float], ...] = ((3, 0.8), (5, 1.5))
    edges = np.zeros_like(gray, dtype=np.uint8)
    mag = np.zeros_like(gray, dtype=np.float32)
    for ksize, sigma in edge_scales:
        blurred = cv2.GaussianBlur(normalized, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
        gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
        scale_mag = cv2.magnitude(gx, gy)
        mag = np.maximum(mag, scale_mag)
        high = float(np.percentile(scale_mag, 92.0))
        if not np.isfinite(high) or high < 1.0:
            high = 1.0
        low = 0.45 * high
        scale_edges = cv2.Canny(blurred, threshold1=low, threshold2=high, L2gradient=True)
        edges = cv2.bitwise_or(edges, scale_edges)

    # Keep only stronger edge responses to suppress texture-like noise.
    edge_idx = edges > 0
    edge_mag = mag[edge_idx]
    if design_dist_to_boundary_px is not None and max_design_distance_px is not None:
        near_design_idx = edge_idx & (design_dist_to_boundary_px <= float(max_design_distance_px))
        near_design_mag = mag[near_design_idx]
        if near_design_mag.size >= 16:
            edge_mag = near_design_mag
    if edge_mag.size > 0:
        strong_thresh = float(np.quantile(edge_mag, edge_strength_quantile))
        yy, xx = np.where(edges > 0)
        keep = mag[yy, xx] >= strong_thresh
        filtered = np.zeros_like(edges)
        filtered[yy[keep], xx[keep]] = 255
        edges = filtered

    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close_kernel, iterations=1)

    # Remove tiny fragments that are typically noise.
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats((edges > 0).astype(np.uint8), connectivity=8)
    out = np.zeros_like(edges)
    for i in range(1, n_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= min_component_area_px:
            out[labels == i] = 255

    if design_dist_to_boundary_px is not None and max_design_distance_px is not None:
        out[design_dist_to_boundary_px > float(max_design_distance_px)] = 0
    return out


def overlay_gds_and_edges_on_warped(
    warped_image: np.ndarray,
    polygons_um: list[np.ndarray],
    bbox_um: tuple[float, float, float, float],
    pixel_size_um: float,
    edges: np.ndarray | None = None,
) -> np.ndarray:
    """Render microscope edges and GDS outlines on warped image for comparison."""
    overlay = _as_bgr(warped_image)
    edge_mask = detect_microscope_edges(warped_image) if edges is None else edges
    if edge_mask.shape[:2] != overlay.shape[:2]:
        raise ValueError("edges shape must match warped image shape")
    overlay[edge_mask > 0] = (255, 255, 0)  # cyan
    contours = _gds_polygons_to_warp_pixels(polygons_um, bbox_um=bbox_um, pixel_size_um=pixel_size_um)
    if contours:
        cv2.polylines(overlay, contours, isClosed=True, color=(0, 255, 255), thickness=1, lineType=cv2.LINE_AA)
    return overlay


def _limit_image_side(image: np.ndarray, max_side_px: int | None) -> np.ndarray:
    """Downsample an image so its longest side is at most ``max_side_px``."""
    if max_side_px is None or max_side_px <= 0:
        return image
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_side_px:
        return image
    scale = float(max_side_px) / float(longest)
    return cv2.resize(
        image,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def _copy_or_write_image(
    source: np.ndarray | Path,
    target_path: Path,
    max_side_px: int | None = None,
) -> Path:
    ensure_parent(target_path)
    if isinstance(source, Path):
        decoded = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
        if decoded is None:
            raise ValueError(f"Failed to read image: {source}")
        image = decoded
    else:
        image = source
    image = _limit_image_side(image, max_side_px)
    if not cv2.imwrite(str(target_path), image):
        raise ValueError(f"Failed to write image: {target_path}")
    return target_path


def _load_residual_summary(residuals_csv: Path | None) -> dict[str, str]:
    if residuals_csv is None or not residuals_csv.exists():
        return {
            "count": "N/A",
            "inliers": "N/A",
            "rms_um": "N/A",
            "median_norm_um": "N/A",
            "max_norm_um": "N/A",
        }

    norms: list[float] = []
    inliers = 0
    count = 0
    with residuals_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            count += 1
            norm = float(row["residual_norm_um"])
            norms.append(norm)
            if int(row.get("inlier", "0")) == 1:
                inliers += 1

    if count == 0:
        return {
            "count": "0",
            "inliers": "0",
            "rms_um": "N/A",
            "median_norm_um": "N/A",
            "max_norm_um": "N/A",
        }

    norms_np = np.asarray(norms, dtype=np.float64)
    rms = float(np.sqrt(np.mean(norms_np**2)))
    return {
        "count": str(count),
        "inliers": str(inliers),
        "rms_um": f"{rms:.4f}",
        "median_norm_um": f"{float(np.median(norms_np)):.4f}",
        "max_norm_um": f"{float(np.max(norms_np)):.4f}",
    }


def _load_confidence_summary(summary_csv: Path | None) -> dict[str, str] | None:
    if summary_csv is None or not summary_csv.exists():
        return None
    out: dict[str, str] = {}
    with summary_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            metric = str(row.get("metric", "")).strip()
            value = str(row.get("value", "")).strip()
            if metric:
                out[metric] = value
    return out or None


def _load_metric_summary(metric_csv: Path | None) -> dict[str, str] | None:
    """Load simple metric/value CSVs used by compare and edge summaries."""
    if metric_csv is None or not metric_csv.exists():
        return None
    out: dict[str, str] = {}
    with metric_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            key = str(row.get("metric", "")).strip()
            value = str(row.get("value", "")).strip()
            unit = str(row.get("unit", "")).strip()
            if key:
                out[key] = f"{value} {unit}".strip()
    return out or None


def _load_residual_values(residuals_csv: Path | None) -> np.ndarray:
    if residuals_csv is None or not residuals_csv.exists():
        return np.zeros((0,), dtype=np.float64)
    values: list[float] = []
    with residuals_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            with suppress(Exception):
                values.append(float(row["residual_norm_um"]))
    return np.asarray(values, dtype=np.float64)


def _plot_residual_hist(values_um: np.ndarray, out_png: Path) -> Path | None:
    if values_um.size == 0:
        return None
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.hist(values_um, bins=min(24, max(8, values_um.size // 2)), color="#1f77b4", alpha=0.85)
    ax.set_xlabel("Residual norm (um)")
    ax.set_ylabel("Count")
    ax.set_title("Residual Distribution")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def _plot_confidence_counts(confidence: dict[str, str] | None, out_png: Path) -> Path | None:
    if confidence is None:
        return None
    with suppress(Exception):
        feature_total = int(confidence.get("feature_total", "0"))
        feature_kept = int(confidence.get("feature_kept", "0"))
        gap_total = int(confidence.get("gap_total", "0"))
        gap_kept = int(confidence.get("gap_kept", "0"))
        feature_excl = max(0, feature_total - feature_kept)
        gap_excl = max(0, gap_total - gap_kept)
    if feature_total + gap_total <= 0:
        return None

    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    labels = ["Feature", "Gap"]
    kept = np.asarray([feature_kept, gap_kept], dtype=np.int32)
    excl = np.asarray([feature_excl, gap_excl], dtype=np.int32)
    x = np.arange(len(labels))
    ax.bar(x, kept, label="Kept", color="#2ca02c")
    ax.bar(x, excl, bottom=kept, label="Excluded", color="#d62728")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Count")
    ax.set_title("Measurement Confidence Filtering")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def _plot_bias_by_id(csv_path: Path, id_col: str, bias_col: str, title: str, out_png: Path) -> Path | None:
    if not csv_path.exists():
        return None
    ids: list[str] = []
    values: list[float] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            with suppress(Exception):
                ids.append(str(row[id_col]))
                values.append(float(row[bias_col]))
    if not values:
        return None
    vals = np.asarray(values, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    x = np.arange(len(vals))
    colors = np.where(vals >= 0.0, "#ff7f0e", "#1f77b4")
    ax.bar(x, vals, color=colors, alpha=0.9)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel(id_col)
    ax.set_ylabel("Bias (um)")
    if len(ids) <= 32:
        ax.set_xticks(x, ids, rotation=75, fontsize=7)
    else:
        ax.set_xticks([])
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def _html_template(
    original_rel: str,
    detect_rel: str,
    warped_rel: str,
    overlay_rel: str,
    edge_overlay_rel: str,
    residual_quiver_rel: str | None,
    residuals: dict[str, str],
    confidence: dict[str, str] | None,
    edge_stats: dict[str, str] | None,
    compare_metrics: dict[str, str] | None,
    data_graphs_html: str,
    extra_panels_html: str,
) -> str:
    confidence_html = ""
    if confidence is not None:
        rows = [
            ("Confidence threshold", confidence.get("confidence_threshold", "N/A")),
            ("Feature kept / total", f"{confidence.get('feature_kept', '0')} / {confidence.get('feature_total', '0')}"),
            ("Gap kept / total", f"{confidence.get('gap_kept', '0')} / {confidence.get('gap_total', '0')}"),
            ("Feature mean confidence", confidence.get("feature_confidence_mean", "N/A")),
            ("Gap mean confidence", confidence.get("gap_confidence_mean", "N/A")),
        ]
        confidence_html = (
            "<h3>Measurement Confidence</h3><table>"
            + "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows)
            + "</table>"
        )

    metric_rows: list[tuple[str, str]] = []
    if edge_stats is not None:
        for key in ("signed_mean", "mean_abs", "p95_abs", "max_abs"):
            if key in edge_stats:
                metric_rows.append((f"Edge {key}", edge_stats[key]))
    if compare_metrics is not None:
        for key in ("xor_area", "xor_area_fraction", "iou", "dice", "best_fit_bias"):
            if key in compare_metrics:
                metric_rows.append((key, compare_metrics[key]))
    metrics_html = ""
    if metric_rows:
        metrics_html = (
            "<h3>Metric Snapshot</h3><table>"
            + "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in metric_rows)
            + "</table>"
        )

    residual_panel = (
        f"""<section class="panel">
      <h2>Residual Quiver</h2>
      <img src="{residual_quiver_rel}" alt="Residual quiver" />
    </section>"""
        if residual_quiver_rel is not None
        else ""
    )

    return f"""<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>optgdsmet QC Report</title>
  <style>
    body {{ font-family: ui-sans-serif, system-ui, sans-serif; margin: 20px; background: #f5f7fa; color: #111; }}
    h1 {{ margin: 0 0 8px; }}
    .summary {{ background: #fff; border: 1px solid #dde3ea; border-radius: 10px; padding: 12px; margin-bottom: 16px; }}
    .grid {{ display: grid; grid-template-columns: repeat(2, minmax(280px, 1fr)); gap: 14px; }}
    .panel {{ background: #fff; border: 1px solid #dde3ea; border-radius: 10px; padding: 10px; }}
    .panel h2 {{ font-size: 15px; margin: 0 0 8px; }}
    .panel img {{ width: 100%; border-radius: 6px; border: 1px solid #e5e7eb; }}
    table {{ border-collapse: collapse; font-size: 13px; }}
    td {{ border: 1px solid #d1d5db; padding: 4px 8px; }}
    .howto p {{ margin: 6px 0; font-size: 13px; }}
  </style>
</head>
<body>
  <h1>optgdsmet QC Report</h1>
  <div class=\"summary\">
    <table>
      <tr><td>Residual count</td><td>{residuals['count']}</td></tr>
      <tr><td>Inliers</td><td>{residuals['inliers']}</td></tr>
      <tr><td>RMS residual (um)</td><td>{residuals['rms_um']}</td></tr>
      <tr><td>Median residual norm (um)</td><td>{residuals['median_norm_um']}</td></tr>
      <tr><td>Max residual norm (um)</td><td>{residuals['max_norm_um']}</td></tr>
    </table>
    {confidence_html}
    {metrics_html}
    {data_graphs_html}
  </div>

  <div class="summary howto">
    <h3>How To Interpret Outputs</h3>
    <p>Registration quality: prioritize low RMS residual and high inlier count.</p>
    <p>Edge/GDS agreement: edge bias near 0 um indicates better boundary alignment.</p>
    <p>CD and gap bias: positive values indicate widening, negative values indicate narrowing relative to design.</p>
    <p>XOR/IoU/Dice: lower XOR and higher IoU/Dice indicate better design-to-print fidelity.</p>
    <p>Defects: red=open and green=bridge regions identify topological print failures.</p>
  </div>

  <div class=\"grid\">
    <section class=\"panel\">
      <h2>Original Image</h2>
      <img src=\"{original_rel}\" alt=\"Original image\" />
    </section>
    <section class=\"panel\">
      <h2>Detections Overlay</h2>
      <img src=\"{detect_rel}\" alt=\"Detections overlay\" />
    </section>
    <section class=\"panel\">
      <h2>Warped Image (GDS Frame)</h2>
      <img src=\"{warped_rel}\" alt=\"Warped image\" />
    </section>
    <section class=\"panel\">
      <h2>GDS Overlay on Warped Image</h2>
      <img src=\"{overlay_rel}\" alt=\"GDS overlay\" />
    </section>
    <section class=\"panel\">
      <h2>Microscope Edges + GDS</h2>
      <img src=\"{edge_overlay_rel}\" alt=\"Edge and GDS overlay\" />
    </section>
    {residual_panel}
    {extra_panels_html}
  </div>
</body>
</html>
"""


def generate_qc_report(
    image_path: str | Path,
    gds_path: str | Path,
    transform_path: str | Path,
    out_html: str | Path,
    cell_name: str | None = None,
    layers: list[int] | None = None,
    warped_image_path: str | Path | None = None,
    edge_strength_quantile: float = 0.70,
    edge_min_component_area_px: int = 40,
    edge_max_design_distance_um: float = 12.0,
    confidence_summary_path: str | Path | None = None,
    edges_path: str | Path | None = None,
    preview_max_side_px: int = 1400,
    open_browser: bool = True,
) -> Path:
    """Generate HTML QC report with four panels and residual summary."""
    image_path = Path(image_path)
    gds_path = Path(gds_path)
    transform_path = Path(transform_path)
    out_html = Path(out_html)

    if not image_path.exists():
        raise ValueError(f"Image does not exist: {image_path}")
    if not gds_path.exists():
        raise ValueError(f"GDS does not exist: {gds_path}")
    if not transform_path.exists():
        raise ValueError(f"Transform JSON does not exist: {transform_path}")

    meta = load_transform_metadata(transform_path)
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Failed to read image: {image_path}")

    report_dir = out_html.parent
    assets_dir = report_dir / f"{out_html.stem}_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    transform_dir = transform_path.parent
    detect_candidate = transform_dir / "fiducials_annot.png"
    warped_candidate = Path(warped_image_path) if warped_image_path is not None else transform_dir / "warped_to_gds.png"
    residuals_candidate = transform_dir / "residuals.csv"
    residual_quiver_candidate = transform_dir / "residuals_quiver.png"
    confidence_candidate = (
        Path(confidence_summary_path)
        if confidence_summary_path is not None
        else transform_dir / "measurement_confidence_summary.csv"
    )
    edge_stats_candidate = transform_dir / "edge_distance_stats.csv"
    compare_metrics_candidate = transform_dir / "compare" / "compare_metrics.csv"
    cd_feature_candidate = transform_dir / "cd_feature_metrics.csv"
    gap_feature_candidate = transform_dir / "gap_feature_metrics.csv"

    if warped_candidate.exists():
        warped_image = cv2.imread(str(warped_candidate), cv2.IMREAD_UNCHANGED)
        if warped_image is None:
            raise ValueError(f"Failed to read warped image: {warped_candidate}")
    else:
        warped = warp_image_to_gds(
            image,
            transform_px_to_um=meta.transform_px_to_um,
            bbox_um=meta.bbox_um,
            pixel_size_um=meta.pixel_size_um,
        )
        warped_image = warped.warped_image

    polygons_um = read_gds_polygons(gds_path, cell_name=cell_name, layers=layers)
    gds_overlay = overlay_gds_on_warped(
        warped_image,
        polygons_um=polygons_um,
        bbox_um=meta.bbox_um,
        pixel_size_um=meta.pixel_size_um,
    )
    design_mask = np.zeros(warped_image.shape[:2], dtype=np.uint8)
    design_contours = _gds_polygons_to_warp_pixels(
        polygons_um,
        bbox_um=meta.bbox_um,
        pixel_size_um=meta.pixel_size_um,
    )
    if design_contours:
        cv2.fillPoly(design_mask, design_contours, 255)
    max_design_distance_px: float | None = None
    if (
        edge_max_design_distance_um > 0.0
        and meta.pixel_size_um > 0.0
        and int(np.count_nonzero(design_mask)) > 0
    ):
        max_design_distance_px = float(edge_max_design_distance_um / meta.pixel_size_um)
    edges: np.ndarray | None = None
    if edges_path is not None:
        edges_candidate = Path(edges_path)
        if edges_candidate.exists():
            loaded_edges = cv2.imread(str(edges_candidate), cv2.IMREAD_GRAYSCALE)
            if loaded_edges is not None and loaded_edges.shape[:2] == warped_image.shape[:2]:
                edges = loaded_edges
    if edges is None:
        edges = detect_microscope_edges(
            warped_image,
            edge_strength_quantile=edge_strength_quantile,
            min_component_area_px=edge_min_component_area_px,
            design_mask=design_mask if int(np.count_nonzero(design_mask)) > 0 else None,
            max_design_distance_px=max_design_distance_px,
        )
    edge_overlay = overlay_gds_and_edges_on_warped(
        warped_image,
        polygons_um=polygons_um,
        bbox_um=meta.bbox_um,
        pixel_size_um=meta.pixel_size_um,
        edges=edges,
    )

    original_asset = _copy_or_write_image(
        image_path, assets_dir / "original.png", max_side_px=preview_max_side_px
    )
    detections_asset = _copy_or_write_image(
        detect_candidate if detect_candidate.exists() else image_path,
        assets_dir / "detections_overlay.png",
        max_side_px=preview_max_side_px,
    )
    warped_asset = _copy_or_write_image(
        warped_image, assets_dir / "warped_to_gds.png", max_side_px=preview_max_side_px
    )
    gds_overlay_asset = _copy_or_write_image(
        gds_overlay, assets_dir / "gds_overlay.png", max_side_px=preview_max_side_px
    )
    edge_overlay_asset = _copy_or_write_image(
        edge_overlay, assets_dir / "gds_edges_overlay.png", max_side_px=preview_max_side_px
    )
    residual_quiver_asset: Path | None = None
    if residual_quiver_candidate.exists():
        residual_quiver_asset = _copy_or_write_image(
            residual_quiver_candidate,
            assets_dir / "residuals_quiver.png",
            max_side_px=preview_max_side_px,
        )

    residuals = _load_residual_summary(residuals_candidate if residuals_candidate.exists() else None)
    confidence = _load_confidence_summary(confidence_candidate if confidence_candidate.exists() else None)
    edge_stats = _load_metric_summary(edge_stats_candidate if edge_stats_candidate.exists() else None)
    compare_metrics = _load_metric_summary(compare_metrics_candidate if compare_metrics_candidate.exists() else None)
    residual_values = _load_residual_values(residuals_candidate if residuals_candidate.exists() else None)

    generated_graphs: list[tuple[str, str]] = []
    residual_hist = _plot_residual_hist(residual_values, assets_dir / "residual_hist.png")
    if residual_hist is not None:
        generated_graphs.append(("Residual Distribution", residual_hist.relative_to(report_dir).as_posix()))
    conf_plot = _plot_confidence_counts(confidence, assets_dir / "confidence_filtering.png")
    if conf_plot is not None:
        generated_graphs.append(("Confidence Filtering", conf_plot.relative_to(report_dir).as_posix()))
    cd_plot = _plot_bias_by_id(
        cd_feature_candidate,
        id_col="feature_id",
        bias_col="width_bias_um",
        title="CD Bias by Feature",
        out_png=assets_dir / "cd_bias_plot.png",
    )
    if cd_plot is not None:
        generated_graphs.append(("CD Bias by Feature", cd_plot.relative_to(report_dir).as_posix()))
    gap_plot = _plot_bias_by_id(
        gap_feature_candidate,
        id_col="gap_id",
        bias_col="gap_bias_um",
        title="Gap Bias by Pair",
        out_png=assets_dir / "gap_bias_plot.png",
    )
    if gap_plot is not None:
        generated_graphs.append(("Gap Bias by Pair", gap_plot.relative_to(report_dir).as_posix()))

    data_graphs_html = ""
    if generated_graphs:
        data_graphs_html = (
            "<h3>Data Graphs</h3>"
            + "".join(
                f"<div style='margin:8px 0'><div style='font-size:13px;margin-bottom:4px'>{title}</div><img src='{rel}' alt='{title}' style='max-width:100%;border:1px solid #e5e7eb;border-radius:6px' /></div>"
                for title, rel in generated_graphs
            )
        )

    extra_image_candidates = [
        ("Edge Distance Map", transform_dir / "edge_distance_map.png"),
        ("Local Edge Bias Map", transform_dir / "local_edge_bias_map.png"),
        ("Local CD Bias Map", transform_dir / "local_cd_bias_map.png"),
        ("Local Gap Bias Map", transform_dir / "local_gap_bias_map.png"),
        ("XOR vs Bias", transform_dir / "compare" / "xor_vs_bias.png"),
        ("Local Bias Map", transform_dir / "compare" / "local_bias_map.png"),
        ("Corner/Tip Debug", transform_dir / "compare" / "corner_tip_debug.png"),
        ("Defect Debug", transform_dir / "compare" / "defect_debug.png"),
    ]
    extra_panels: list[str] = []
    for title, candidate in extra_image_candidates:
        if not candidate.exists():
            continue
        target = assets_dir / candidate.name
        asset = _copy_or_write_image(candidate, target)
        rel = asset.relative_to(report_dir).as_posix()
        extra_panels.append(
            f"""<section class="panel">
      <h2>{title}</h2>
      <img src="{rel}" alt="{title}" />
    </section>"""
        )
    extra_panels_html = "\n".join(extra_panels)

    html = _html_template(
        original_rel=original_asset.relative_to(report_dir).as_posix(),
        detect_rel=detections_asset.relative_to(report_dir).as_posix(),
        warped_rel=warped_asset.relative_to(report_dir).as_posix(),
        overlay_rel=gds_overlay_asset.relative_to(report_dir).as_posix(),
        edge_overlay_rel=edge_overlay_asset.relative_to(report_dir).as_posix(),
        residual_quiver_rel=residual_quiver_asset.relative_to(report_dir).as_posix() if residual_quiver_asset else None,
        residuals=residuals,
        confidence=confidence,
        edge_stats=edge_stats,
        compare_metrics=compare_metrics,
        data_graphs_html=data_graphs_html,
        extra_panels_html=extra_panels_html,
    )
    ensure_parent(out_html)
    out_html.write_text(html, encoding="utf-8")

    has_gui = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if open_browser and has_gui:
        with suppress(Exception):
            if os.name == "posix":
                opener = "open" if Path("/usr/bin/open").exists() else "xdg-open"
                subprocess.Popen(  # noqa: S603
                    [opener, str(out_html.resolve())],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

    return out_html
