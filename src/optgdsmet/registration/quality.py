"""Registration quality metrics that remain informative for 3-point fits."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class OverlayQuality:
    """Design-to-image overlay agreement after warping into the GDS frame."""

    median_edge_residual_um: float
    p95_edge_residual_um: float
    mean_edge_residual_um: float
    sampled_edge_count: int
    triangle_scale_ratio: float
    triangle_angle_error_deg: float


def _as_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError("image must be grayscale or BGR/BGRA")


def _triangle_side_lengths(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape != (3, 2):
        raise ValueError("triangle points must have shape (3, 2)")
    return np.array(
        [
            float(np.linalg.norm(pts[1] - pts[0])),
            float(np.linalg.norm(pts[2] - pts[1])),
            float(np.linalg.norm(pts[0] - pts[2])),
        ],
        dtype=np.float64,
    )


def _triangle_angles_deg(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    angles: list[float] = []
    for i in range(3):
        a = pts[(i - 1) % 3] - pts[i]
        b = pts[(i + 1) % 3] - pts[i]
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-12 or nb < 1e-12:
            angles.append(float("nan"))
            continue
        cos = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
        angles.append(float(np.degrees(np.arccos(cos))))
    return np.asarray(angles, dtype=np.float64)


def triangle_consistency(
    image_points_um: np.ndarray,
    gds_points_um: np.ndarray,
) -> tuple[float, float]:
    """Compare fiducial triangles after both are expressed in microns.

    Returns ``(scale_ratio, max_angle_error_deg)``. A well-matched 3-mark set
    has scale ratio near 1 and a small angle error. This remains informative
    even when a 3-point affine fit reports near-zero residuals.
    """
    img = np.asarray(image_points_um, dtype=np.float64)
    gds = np.asarray(gds_points_um, dtype=np.float64)
    if img.shape != (3, 2) or gds.shape != (3, 2):
        return float("nan"), float("nan")

    img_sides = _triangle_side_lengths(img)
    gds_sides = _triangle_side_lengths(gds)
    if np.any(gds_sides < 1e-9) or np.any(img_sides < 1e-9):
        return float("nan"), float("nan")

    scale_ratio = float(np.median(img_sides / gds_sides))
    angle_err = float(np.nanmax(np.abs(_triangle_angles_deg(img) - _triangle_angles_deg(gds))))
    return scale_ratio, angle_err


def measure_overlay_quality(
    warped_image: np.ndarray,
    design_mask: np.ndarray,
    pixel_size_um: float,
    *,
    image_fiducials_um: np.ndarray | None = None,
    gds_fiducials_um: np.ndarray | None = None,
    max_design_distance_um: float = 2.0,
    edges: np.ndarray | None = None,
    exclusion_mask: np.ndarray | None = None,
) -> OverlayQuality:
    """Measure how closely warped image edges follow the design boundary."""
    if pixel_size_um <= 0:
        raise ValueError("pixel_size_um must be positive")
    gray = _as_gray(warped_image)
    design = (design_mask > 0).astype(np.uint8)
    if design.shape != gray.shape:
        raise ValueError("design_mask must match warped image shape")

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    boundary = cv2.morphologyEx(design * 255, cv2.MORPH_GRADIENT, kernel)
    if int(np.count_nonzero(boundary)) == 0:
        eroded = cv2.erode(design, kernel, iterations=1)
        boundary = ((design > 0) & (eroded == 0)).astype(np.uint8) * 255

    dist_to_boundary_px = cv2.distanceTransform((boundary == 0).astype(np.uint8), cv2.DIST_L2, 3)
    max_dist_px = max(1.0, float(max_design_distance_um) / float(pixel_size_um))
    from optgdsmet.reports.qc import detect_microscope_edges

    if edges is None:
        edge_mask = detect_microscope_edges(
            gray,
            design_mask=design,
            max_design_distance_px=max_dist_px,
        )
    else:
        edge_mask = np.asarray(edges)
        if edge_mask.shape[:2] != gray.shape:
            raise ValueError("edges must match warped image shape")
    edge_keep = edge_mask > 0
    if exclusion_mask is not None:
        if exclusion_mask.shape != gray.shape:
            raise ValueError("exclusion_mask must match warped image shape")
        edge_keep &= exclusion_mask == 0
    edge_vals = dist_to_boundary_px[edge_keep] * float(pixel_size_um)
    if edge_vals.size == 0:
        median = float("nan")
        p95 = float("nan")
        mean = float("nan")
        count = 0
    else:
        median = float(np.median(edge_vals))
        p95 = float(np.percentile(edge_vals, 95))
        mean = float(np.mean(edge_vals))
        count = int(edge_vals.size)

    scale_ratio = float("nan")
    angle_err = float("nan")
    if image_fiducials_um is not None and gds_fiducials_um is not None:
        scale_ratio, angle_err = triangle_consistency(image_fiducials_um, gds_fiducials_um)

    return OverlayQuality(
        median_edge_residual_um=median,
        p95_edge_residual_um=p95,
        mean_edge_residual_um=mean,
        sampled_edge_count=count,
        triangle_scale_ratio=scale_ratio,
        triangle_angle_error_deg=angle_err,
    )
