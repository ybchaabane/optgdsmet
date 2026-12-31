"""Prototype extraction of printed geometry from warped microscope images."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import gdstk
import numpy as np


@dataclass(frozen=True)
class RasterFrame:
    """Mapping from warped image pixels to GDS microns."""

    bbox_um: tuple[float, float, float, float]
    pixel_size_um: float


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError("Unsupported image shape for grayscale conversion")


def load_raster_frame_from_transform(path: str | Path) -> RasterFrame:
    """Load frame metadata from transform JSON emitted by register command."""
    transform_path = Path(path)
    payload = json.loads(transform_path.read_text(encoding="utf-8"))
    bbox = payload.get("bbox_um")
    if not isinstance(bbox, dict):
        raise ValueError("Transform JSON missing bbox_um object")

    required = ("xmin", "ymin", "xmax", "ymax")
    if any(key not in bbox for key in required):
        raise ValueError("Transform JSON bbox_um must include xmin,ymin,xmax,ymax")

    pixel_size_um = float(payload.get("pixel_size_um", 0.0))
    if pixel_size_um <= 0:
        raise ValueError("Transform JSON must include positive pixel_size_um")

    bbox_um = (
        float(bbox["xmin"]),
        float(bbox["ymin"]),
        float(bbox["xmax"]),
        float(bbox["ymax"]),
    )
    return RasterFrame(bbox_um=bbox_um, pixel_size_um=pixel_size_um)


def _remove_small_components(mask: np.ndarray, min_area_px: int) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area >= min_area_px:
            cleaned[labels == label] = 255
    return cleaned


def extract_printed_mask(
    warped_image: np.ndarray,
    design_prior_mask: np.ndarray | None = None,
    adaptive_block_size: int = 35,
    adaptive_c: float = 5.0,
    min_component_area_px: int = 30,
) -> np.ndarray:
    """Segment printed features from warped image into a binary mask."""
    gray = _to_grayscale(warped_image)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    block_size = max(3, int(adaptive_block_size))
    if block_size % 2 == 0:
        block_size += 1

    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        float(adaptive_c),
    )

    if design_prior_mask is not None:
        prior = (design_prior_mask > 0).astype(np.uint8)
        if prior.shape != gray.shape:
            raise ValueError("design_prior_mask must have same shape as warped image")

        kernel = np.ones((5, 5), dtype=np.uint8)
        prior_dilated = cv2.dilate(prior, kernel, iterations=1)

        inside = gray[prior_dilated > 0]
        outside = gray[prior_dilated == 0]
        if inside.size == 0 or outside.size == 0:
            guided = adaptive
        else:
            dark_features = float(np.mean(inside)) < float(np.mean(outside))
            if dark_features:
                t = float(np.percentile(inside, 70))
                guided = np.zeros_like(gray, dtype=np.uint8)
                guided[gray <= t] = 255
            else:
                t = float(np.percentile(inside, 30))
                guided = np.zeros_like(gray, dtype=np.uint8)
                guided[gray >= t] = 255
            guided = cv2.bitwise_and(guided, guided, mask=(prior_dilated * 255).astype(np.uint8))
        mask = cv2.bitwise_or(adaptive, guided)
        # Topographic SEM/optical images often yield ridge edges rather than
        # filled interiors. Close inside a dilated design prior so compare/IoU
        # sees fabricated regions instead of outlines.
        fill_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, fill_kernel, iterations=2)
        mask = cv2.bitwise_and(mask, (prior_dilated * 255).astype(np.uint8))
    else:
        mask = adaptive

    kernel_open = np.ones((3, 3), dtype=np.uint8)
    kernel_close = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
    mask = _remove_small_components(mask, min_area_px=max(1, int(min_component_area_px)))
    return mask


def _pixel_to_um(points_px: np.ndarray, frame: RasterFrame) -> np.ndarray:
    xmin, _, _, ymax = frame.bbox_um
    x_um = xmin + (points_px[:, 0] + 0.5) * frame.pixel_size_um
    y_um = ymax - (points_px[:, 1] + 0.5) * frame.pixel_size_um
    return np.column_stack([x_um, y_um]).astype(np.float64)


def mask_to_polygons_um(
    mask: np.ndarray,
    frame: RasterFrame,
    min_area_px: float = 20.0,
    simplify_tolerance_px: float = 1.0,
) -> list[np.ndarray]:
    """Convert binary mask contours to simplified polygons in microns."""
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons_um: list[np.ndarray] = []

    for contour in contours:
        area_px = float(cv2.contourArea(contour))
        if area_px < float(min_area_px):
            continue

        eps = float(max(0.0, simplify_tolerance_px)) * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon=eps, closed=True)
        if approx.shape[0] < 3:
            continue

        pts = approx.reshape(-1, 2).astype(np.float64)
        poly_um = _pixel_to_um(pts, frame)
        if poly_um.shape[0] >= 3:
            polygons_um.append(poly_um)

    return polygons_um


def write_polygons_to_gds(
    polygons_um: list[np.ndarray],
    out_gds: str | Path,
    layer: int = 101,
    datatype: int = 0,
    cell_name: str = "PRINTED",
) -> Path:
    """Write polygon list (in um) to a GDS file."""
    if not polygons_um:
        raise ValueError("No polygons to write to GDS")

    out_path = Path(out_gds)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell(cell_name)
    for poly in polygons_um:
        cell.add(gdstk.Polygon(poly, layer=int(layer), datatype=int(datatype)))

    lib.write_gds(out_path)
    return out_path


def extract_printed_gds_from_warped(
    warped_image_path: str | Path,
    out_gds_path: str | Path,
    debug_mask_path: str | Path | None = None,
    transform_json_path: str | Path | None = None,
    design_prior_mask_path: str | Path | None = None,
    layer: int = 101,
    min_component_area_px: int = 30,
    min_polygon_area_px: float = 20.0,
    simplify_tolerance_px: float = 0.01,
) -> tuple[Path, np.ndarray, list[np.ndarray]]:
    """Segment, polygonize, and export printed geometry from warped image."""
    warped_path = Path(warped_image_path)
    image = cv2.imread(str(warped_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Failed to read warped image: {warped_path}")

    if transform_json_path is None:
        candidate = warped_path.parent / "transform.json"
        if not candidate.exists():
            raise ValueError(
                "transform.json not found next to warped image. Provide --transform-json explicitly."
            )
        transform_json_path = candidate

    frame = load_raster_frame_from_transform(transform_json_path)

    design_prior = None
    if design_prior_mask_path is not None:
        prior_img = cv2.imread(str(design_prior_mask_path), cv2.IMREAD_GRAYSCALE)
        if prior_img is None:
            raise ValueError(f"Failed to read design prior mask: {design_prior_mask_path}")
        design_prior = prior_img

    mask = extract_printed_mask(
        image,
        design_prior_mask=design_prior,
        min_component_area_px=min_component_area_px,
    )
    polygons_um = mask_to_polygons_um(
        mask,
        frame=frame,
        min_area_px=min_polygon_area_px,
        simplify_tolerance_px=simplify_tolerance_px,
    )
    out_path = write_polygons_to_gds(polygons_um, out_gds_path, layer=layer)

    if debug_mask_path is not None:
        dbg = Path(debug_mask_path)
        dbg.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(dbg), mask):
            raise ValueError(f"Failed to write debug mask: {dbg}")

    return out_path, mask, polygons_um
