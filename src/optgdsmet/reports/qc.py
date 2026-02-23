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
import numpy as np

from optgdsmet.gds.layout import read_gds_polygons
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

    bbox = payload.get("bbox_um", {})
    bbox_um = (
        float(bbox["xmin"]),
        float(bbox["ymin"]),
        float(bbox["xmax"]),
        float(bbox["ymax"]),
    )
    pixel_size_um = float(payload["pixel_size_um"])

    return TransformMetadata(transform_px_to_um=matrix, bbox_um=bbox_um, pixel_size_um=pixel_size_um)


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
    xmin, _, _, ymax = bbox_um
    contours: list[np.ndarray] = []

    for poly in polygons_um:
        cols = (poly[:, 0] - xmin) / pixel_size_um
        rows = (ymax - poly[:, 1]) / pixel_size_um
        contour = np.round(np.column_stack([cols, rows])).astype(np.int32)
        if contour.shape[0] >= 2:
            contours.append(contour.reshape(-1, 1, 2))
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
) -> np.ndarray:
    """Detect microscope edges in warped GDS frame using adaptive Canny thresholds."""
    gray = warped_image
    if gray.ndim == 3 and gray.shape[2] in {3, 4}:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY if gray.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
    if gray.ndim != 2:
        raise ValueError("warped_image must be a grayscale or BGR/BGRA image")
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    high = float(np.percentile(mag, 92.0))
    if high < 1.0:
        high = 1.0
    low = 0.45 * high
    edges = cv2.Canny(blurred, threshold1=low, threshold2=high, L2gradient=True)

    if not (0.0 < edge_strength_quantile < 1.0):
        raise ValueError("edge_strength_quantile must be in (0, 1)")
    if min_component_area_px < 1:
        raise ValueError("min_component_area_px must be >= 1")

    # Keep only stronger edge responses to suppress texture-like noise.
    edge_mag = mag[edges > 0]
    if edge_mag.size > 0:
        strong_thresh = float(np.quantile(edge_mag, edge_strength_quantile))
        yy, xx = np.where(edges > 0)
        keep = mag[yy, xx] >= strong_thresh
        filtered = np.zeros_like(edges)
        filtered[yy[keep], xx[keep]] = 255
        edges = filtered

    # Remove tiny fragments that are typically noise.
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats((edges > 0).astype(np.uint8), connectivity=8)
    out = np.zeros_like(edges)
    for i in range(1, n_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= min_component_area_px:
            out[labels == i] = 255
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


def _copy_or_write_image(source: np.ndarray | Path, target_path: Path) -> Path:
    ensure_parent(target_path)
    if isinstance(source, Path):
        decoded = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
        if decoded is None:
            raise ValueError(f"Failed to read image: {source}")
        if not cv2.imwrite(str(target_path), decoded):
            raise ValueError(f"Failed to write image: {target_path}")
    else:
        if not cv2.imwrite(str(target_path), source):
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


def _html_template(
    original_rel: str,
    detect_rel: str,
    warped_rel: str,
    overlay_rel: str,
    edge_overlay_rel: str,
    residuals: dict[str, str],
) -> str:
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
    edges = detect_microscope_edges(
        warped_image,
        edge_strength_quantile=edge_strength_quantile,
        min_component_area_px=edge_min_component_area_px,
    )
    edge_overlay = overlay_gds_and_edges_on_warped(
        warped_image,
        polygons_um=polygons_um,
        bbox_um=meta.bbox_um,
        pixel_size_um=meta.pixel_size_um,
        edges=edges,
    )

    original_asset = _copy_or_write_image(image_path, assets_dir / "original.png")
    detections_asset = _copy_or_write_image(
        detect_candidate if detect_candidate.exists() else image_path,
        assets_dir / "detections_overlay.png",
    )
    warped_asset = _copy_or_write_image(warped_image, assets_dir / "warped_to_gds.png")
    gds_overlay_asset = _copy_or_write_image(gds_overlay, assets_dir / "gds_overlay.png")
    edge_overlay_asset = _copy_or_write_image(edge_overlay, assets_dir / "gds_edges_overlay.png")

    residuals = _load_residual_summary(residuals_candidate if residuals_candidate.exists() else None)

    html = _html_template(
        original_rel=original_asset.relative_to(report_dir).as_posix(),
        detect_rel=detections_asset.relative_to(report_dir).as_posix(),
        warped_rel=warped_asset.relative_to(report_dir).as_posix(),
        overlay_rel=gds_overlay_asset.relative_to(report_dir).as_posix(),
        edge_overlay_rel=edge_overlay_asset.relative_to(report_dir).as_posix(),
        residuals=residuals,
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
