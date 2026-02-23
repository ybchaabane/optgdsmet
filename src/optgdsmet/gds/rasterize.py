"""Rasterization helpers for GDS polygons."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PolygonArray = np.ndarray
BBoxUm = tuple[float, float, float, float]


@dataclass(frozen=True)
class RasterizationResult:
    """Rasterization output mask and pixel-to-layout affine transform."""

    mask: np.ndarray
    pixel_to_gds_affine: np.ndarray


def _bbox_to_tuple(bbox_um: BBoxUm) -> tuple[float, float, float, float]:
    return (float(bbox_um[0]), float(bbox_um[1]), float(bbox_um[2]), float(bbox_um[3]))


def _cache_key(pixel_size_um: float, bbox_um: BBoxUm, cache_tag: str) -> str:
    payload = {
        "pixel_size_um": float(pixel_size_um),
        "bbox_um": _bbox_to_tuple(bbox_um),
        "cache_tag": cache_tag,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return digest[:24]


def rasterize_polygons_cached(
    polygons: list[PolygonArray],
    pixel_size_um: float,
    bbox_um: BBoxUm,
    cache_dir: str | Path | None = None,
    cache_tag: str = "",
) -> RasterizationResult:
    """Rasterize with optional on-disk cache keyed by pixel size/bbox/tag."""
    if cache_dir is None:
        return rasterize_polygons(polygons, pixel_size_um=pixel_size_um, bbox_um=bbox_um)

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    key = _cache_key(pixel_size_um, bbox_um, cache_tag=cache_tag)
    cache_path = cache_root / f"raster_{key}.npz"
    if cache_path.exists():
        data = np.load(cache_path)
        return RasterizationResult(
            mask=data["mask"].astype(np.uint8),
            pixel_to_gds_affine=data["pixel_to_gds_affine"].astype(np.float64),
        )

    result = rasterize_polygons(polygons, pixel_size_um=pixel_size_um, bbox_um=bbox_um)
    np.savez_compressed(
        cache_path,
        mask=result.mask.astype(np.uint8),
        pixel_to_gds_affine=result.pixel_to_gds_affine.astype(np.float64),
    )
    return result


def compute_bbox_from_fiducials(fiducials_um: np.ndarray, margin_um: float = 0.0) -> BBoxUm:
    """Compute an axis-aligned bbox from fiducial XY points in microns."""
    points = np.asarray(fiducials_um, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] == 0:
        raise ValueError("fiducials_um must be a non-empty Nx2 array.")

    min_xy = points.min(axis=0)
    max_xy = points.max(axis=0)
    return (
        float(min_xy[0] - margin_um),
        float(min_xy[1] - margin_um),
        float(max_xy[0] + margin_um),
        float(max_xy[1] + margin_um),
    )


def compute_bbox_from_center_size(center_um: tuple[float, float], size_um: tuple[float, float]) -> BBoxUm:
    """Compute bbox from center and size values in microns."""
    cx, cy = center_um
    sx, sy = size_um
    if sx <= 0 or sy <= 0:
        raise ValueError("size_um values must be positive.")

    half_w = 0.5 * sx
    half_h = 0.5 * sy
    return (cx - half_w, cy - half_h, cx + half_w, cy + half_h)


def compute_bbox_from_polygons(polygons: list[PolygonArray], margin_um: float = 0.0) -> BBoxUm:
    """Compute bbox from all polygon vertices in microns."""
    if not polygons:
        raise ValueError("polygons must not be empty.")
    stacked = np.vstack([np.asarray(poly, dtype=np.float64) for poly in polygons])
    min_xy = stacked.min(axis=0)
    max_xy = stacked.max(axis=0)
    return (
        float(min_xy[0] - margin_um),
        float(min_xy[1] - margin_um),
        float(max_xy[0] + margin_um),
        float(max_xy[1] + margin_um),
    )


def rasterize_polygons(
    polygons: list[PolygonArray], pixel_size_um: float, bbox_um: BBoxUm
) -> RasterizationResult:
    """Rasterize polygons into a binary mask and return pixel-to-GDS transform."""
    if pixel_size_um <= 0:
        raise ValueError("pixel_size_um must be positive.")
    if not polygons:
        raise ValueError("polygons must not be empty.")

    xmin, ymin, xmax, ymax = bbox_um
    if xmax <= xmin or ymax <= ymin:
        raise ValueError("bbox_um must satisfy xmax > xmin and ymax > ymin.")

    width_px = max(1, int(math.ceil((xmax - xmin) / pixel_size_um)))
    height_px = max(1, int(math.ceil((ymax - ymin) / pixel_size_um)))

    mask = np.zeros((height_px, width_px), dtype=np.uint8)

    for polygon in polygons:
        pts = np.asarray(polygon, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
            continue

        cols = (pts[:, 0] - xmin) / pixel_size_um
        rows = (ymax - pts[:, 1]) / pixel_size_um
        contour = np.round(np.column_stack([cols, rows])).astype(np.int32)
        cv2.fillPoly(mask, [contour], color=1)

    affine = np.array(
        [
            [pixel_size_um, 0.0, xmin + 0.5 * pixel_size_um],
            [0.0, -pixel_size_um, ymax - 0.5 * pixel_size_um],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    return RasterizationResult(mask=mask, pixel_to_gds_affine=affine)
