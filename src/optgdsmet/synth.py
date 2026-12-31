"""Synthetic GDS layouts and phenomenological microscope images."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import yaml

from optgdsmet.gds.layout import read_gds_polygons
from optgdsmet.gds.rasterize import compute_bbox_from_polygons, rasterize_polygons

MicroscopeMode = Literal["sem", "phase"]

_LAYER = (1, 0)
_FIDUCIAL_BOX_UM = 8.0
_FIDUCIAL_LINE_UM = 0.85
_LAYOUT_BBOX_UM = (0.0, 0.0, 118.0, 64.0)
_FIDUCIALS_UM = {
    "TL": (10.0, 54.0),
    "BL": (10.0, 10.0),
    "BR": (108.0, 10.0),
}
_DEVICE_ORIGIN_UM = (20.0, 15.0)
_DEVICE_SIZE_UM = (90.0, 42.0)
_LAYOUT_SEED = 7
_LANDMARK_SIZE_UM = 3.0
_LANDMARKS_UM = {
    "L1": (32.0, 10.0),
    "L2": (62.0, 10.0),
    "L3": (92.0, 10.0),
    "L4": (62.0, 59.0),
}
DEVICE_BBOX_UM = (
    _DEVICE_ORIGIN_UM[0],
    _DEVICE_ORIGIN_UM[1],
    _DEVICE_ORIGIN_UM[0] + _DEVICE_SIZE_UM[0],
    _DEVICE_ORIGIN_UM[1] + _DEVICE_SIZE_UM[1],
)


@dataclass(frozen=True)
class SyntheticSpec:
    """Generator settings. Defaults reproduce the public seed-7 demo."""

    seed: int = 7
    with_fiducials: bool = True
    with_landmarks: bool = False
    sem_angle_deg: float = 1.4
    phase_angle_deg: float = 1.1
    scale: float = 1.04
    translation_px: tuple[float, float] = (0.0, 0.0)
    noise_sigma: float = 0.0
    blur_sigma: float = 0.0
    contrast: float = 1.0
    bias_px: int = 0
    write_truth_masks: bool = False


@dataclass(frozen=True)
class SyntheticDemo:
    """Paths and ground-truth metadata written by the synthetic generator."""

    out_dir: Path
    gds_path: Path
    sem_image_path: Path
    phase_image_path: Path
    config_path: Path
    fiducials_gds_path: Path
    truth_path: Path
    expected_size_px: float
    pixel_size_um: float
    has_fiducials: bool


def _require_gdsfactory() -> Any:
    try:
        import gdsfactory as gf
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "Synthetic layout generation requires gdsfactory. "
            "Install it with: uv sync --extra synth"
        ) from exc
    gf.gpdk.PDK.activate()
    return gf


def _rectangle(gf: Any, xmin: float, ymin: float, xmax: float, ymax: float) -> Any:
    component = gf.Component()
    component.add_polygon(
        [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)],
        layer=_LAYER,
    )
    return component


def _add_cross_in_box(gf: Any, parent: Any, center_um: tuple[float, float]) -> None:
    cx, cy = center_um
    half = 0.5 * _FIDUCIAL_BOX_UM
    line = _FIDUCIAL_LINE_UM
    outer = _rectangle(gf, cx - half, cy - half, cx + half, cy + half)
    inner = _rectangle(
        gf,
        cx - half + line,
        cy - half + line,
        cx + half - line,
        cy + half - line,
    )
    ring = gf.boolean(outer, inner, operation="not", layer=_LAYER)
    arm = 0.32 * _FIDUCIAL_BOX_UM
    horiz = _rectangle(gf, cx - arm, cy - 0.5 * line, cx + arm, cy + 0.5 * line)
    vert = _rectangle(gf, cx - 0.5 * line, cy - arm, cx + 0.5 * line, cy + arm)
    cross = gf.boolean(horiz, vert, operation="or", layer=_LAYER)
    mark = gf.boolean(ring, cross, operation="or", layer=_LAYER)
    parent.add_ref(mark)


def _anisotropic_field(
    shape: tuple[int, int],
    rng: np.random.Generator,
    sigma_x: float,
    sigma_y: float,
) -> np.ndarray:
    noise = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
    field = cv2.GaussianBlur(noise, (0, 0), sigmaX=sigma_x, sigmaY=sigma_y)
    field -= float(field.mean())
    scale = float(np.max(np.abs(field))) + 1e-6
    return field / scale


def _freeform_device_mask(pixel_size_um: float, seed: int) -> np.ndarray:
    """Build an original freeform slab with carved channels, a bottom rail, and right-hand tapers."""
    rng = np.random.default_rng(seed)
    width_px = max(32, int(round(_DEVICE_SIZE_UM[0] / pixel_size_um)))
    height_px = max(32, int(round(_DEVICE_SIZE_UM[1] / pixel_size_um)))
    yy, xx = np.mgrid[:height_px, :width_px].astype(np.float32)
    x_n = xx / max(width_px - 1, 1)
    y_n = yy / max(height_px - 1, 1)

    slab_right = int(round(0.80 * (width_px - 1)))
    mask = np.zeros((height_px, width_px), dtype=np.uint8)
    margin = max(3, int(round(0.6 / pixel_size_um)))
    rail_h = max(5, int(round(1.5 / pixel_size_um)))

    coarse = _anisotropic_field((height_px, width_px), rng, sigma_x=8.0, sigma_y=3.2)
    mid = _anisotropic_field((height_px, width_px), rng, sigma_x=4.0, sigma_y=1.8)
    diagonal = _anisotropic_field((height_px, width_px), rng, sigma_x=6.0, sigma_y=1.7)
    field = 0.46 * coarse + 0.32 * mid + 0.22 * diagonal
    field += 0.28 * np.sin(2.0 * np.pi * (1.8 * x_n + 1.1 * y_n))
    field += 0.14 * np.sin(2.0 * np.pi * (3.1 * x_n - 0.6 * y_n))

    slab = np.zeros_like(mask, dtype=bool)
    slab[margin : height_px - rail_h, margin:slab_right] = True
    ribbons = np.abs(field) < 0.085
    lobes = field > float(np.quantile(field[slab], 0.90))
    mask[slab & (ribbons | lobes)] = 1
    mask[:, slab_right:] = 0
    mask[:margin, :] = 0
    mask[:, :margin] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.05)
    mask = (mask > 0.42).astype(np.uint8)

    inv = (1 - mask).astype(np.uint8)
    n_holes, hole_labels, hole_stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    min_hole = max(12, int(round(0.55 / (pixel_size_um * pixel_size_um))))
    for label in range(1, n_holes):
        x, y, w, h, area = hole_stats[label]
        touches_border = x == 0 or y == 0 or x + w >= width_px or y + h >= height_px
        if (not touches_border) and int(area) < min_hole:
            mask[hole_labels == label] = 1

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(36, int(round(1.4 / (pixel_size_um * pixel_size_um))))
    cleaned = np.zeros_like(mask)
    for label in range(1, n_labels):
        if int(stats[label, cv2.CC_STAT_AREA]) >= min_area:
            cleaned[labels == label] = 1
    mask = cleaned

    for tip_y, length_um, half_um in ((0.30, 16.0, 5.0), (0.62, 13.0, 4.3)):
        base_x = slab_right - 4
        tip_x = min(width_px - 2, base_x + int(round(length_um / pixel_size_um)))
        cy = int(round(tip_y * (height_px - 1)))
        half = max(3, int(round(half_um / pixel_size_um)))
        taper = np.array(
            [
                [base_x, cy - half],
                [tip_x, cy],
                [base_x, cy + half],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [taper], 1)

    mask[-rail_h:, margin:slab_right] = 1
    return mask


def _mask_to_polygons(
    mask: np.ndarray, origin_um: tuple[float, float], pixel_size_um: float
) -> list[np.ndarray]:
    """Convert a binary mask into simple GDS polygons, cutting holes out of parents."""
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return []
    hierarchy = hierarchy[0]
    polygons: list[np.ndarray] = []

    def _to_um(contour: np.ndarray) -> np.ndarray:
        pts = contour.reshape(-1, 2).astype(np.float64)
        x = origin_um[0] + (pts[:, 0] + 0.5) * pixel_size_um
        y = origin_um[1] + (_DEVICE_SIZE_UM[1] - (pts[:, 1] + 0.5) * pixel_size_um)
        simplified = cv2.approxPolyDP(
            np.column_stack([x, y]).astype(np.float32),
            epsilon=0.35 * pixel_size_um,
            closed=True,
        )
        return simplified.reshape(-1, 2).astype(np.float64)

    for index, contour in enumerate(contours):
        if hierarchy[index][3] != -1:
            continue
        if contour.shape[0] < 3:
            continue
        outer = _to_um(contour)
        if outer.shape[0] < 3:
            continue
        child = hierarchy[index][2]
        holes: list[np.ndarray] = []
        while child != -1:
            hole = _to_um(contours[child])
            if hole.shape[0] >= 3:
                holes.append(hole)
            child = hierarchy[child][0]
        polygons.extend(_fracture_polygon(outer, holes))
    return polygons


def _fracture_polygon(outer: np.ndarray, holes: list[np.ndarray]) -> list[np.ndarray]:
    """Turn a possibly holed contour into simple polygons the rasterizer can fill."""
    from shapely.geometry import Polygon
    from shapely.validation import make_valid

    geom = Polygon(outer, holes)
    if not geom.is_valid:
        geom = make_valid(geom)
    if geom.is_empty:
        return []

    parts: list[Any]
    if geom.geom_type == "Polygon":
        parts = [geom]
    elif geom.geom_type == "MultiPolygon":
        parts = list(geom.geoms)
    else:
        parts = [item for item in getattr(geom, "geoms", []) if item.geom_type == "Polygon"]

    fractured: list[np.ndarray] = []
    for part in parts:
        if part.is_empty or part.area <= 0.0:
            continue
        if not part.interiors:
            coords = np.asarray(part.exterior.coords[:-1], dtype=np.float64)
            if coords.shape[0] >= 3:
                fractured.append(coords)
            continue
        import gdstk

        solid = gdstk.Polygon(np.asarray(part.exterior.coords[:-1], dtype=np.float64))
        cutters = [
            gdstk.Polygon(np.asarray(ring.coords[:-1], dtype=np.float64))
            for ring in part.interiors
            if len(ring.coords) >= 4
        ]
        pieces = gdstk.boolean([solid], cutters, "not") if cutters else [solid]
        if not pieces:
            coords = np.asarray(part.exterior.coords[:-1], dtype=np.float64)
            if coords.shape[0] >= 3:
                fractured.append(coords)
            continue
        for piece in pieces:
            coords = np.asarray(piece.points, dtype=np.float64)
            if coords.shape[0] >= 3:
                fractured.append(coords)
    return fractured


def _add_square_landmark(gf: Any, parent: Any, center_um: tuple[float, float]) -> None:
    cx, cy = center_um
    half = 0.5 * _LANDMARK_SIZE_UM
    parent.add_ref(_rectangle(gf, cx - half, cy - half, cx + half, cy + half))


def build_synthetic_layout(
    gds_path: Path,
    with_fiducials: bool = True,
    seed: int = _LAYOUT_SEED,
    with_landmarks: bool = False,
) -> dict[str, tuple[float, float]]:
    """Write a freeform device layout with optional corner fiducials."""
    gf = _require_gdsfactory()
    layout = gf.Component(f"OPTGDSMET_SYNTH_{uuid.uuid4().hex[:10]}")
    fiducials: dict[str, tuple[float, float]] = {}
    if with_fiducials:
        for name, center in _FIDUCIALS_UM.items():
            _add_cross_in_box(gf, layout, center)
            fiducials[name] = center
    if with_landmarks:
        for center in _LANDMARKS_UM.values():
            _add_square_landmark(gf, layout, center)

    mask = _freeform_device_mask(pixel_size_um=0.05, seed=seed)
    for points in _mask_to_polygons(mask, _DEVICE_ORIGIN_UM, 0.05):
        layout.add_polygon(points, layer=_LAYER)

    gds_path.parent.mkdir(parents=True, exist_ok=True)
    layout.write_gds(gds_path)
    return fiducials


def _raster_mask(gds_path: Path, pixel_size_um: float) -> tuple[np.ndarray, np.ndarray]:
    polygons = read_gds_polygons(gds_path)
    bbox = compute_bbox_from_polygons(polygons, margin_um=4.0)
    raster = rasterize_polygons(polygons, pixel_size_um=pixel_size_um, bbox_um=bbox)
    return raster.mask.astype(np.uint8), raster.pixel_to_gds_affine


def _process_mask(mask: np.ndarray, rng: np.random.Generator, bias_px: int = 0) -> np.ndarray:
    """Apply lithography-like bias, corner rounding, and line-edge roughness."""
    binary = (mask > 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    rounded = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    rounded = cv2.morphologyEx(rounded, cv2.MORPH_OPEN, kernel)

    noise = rng.normal(0.0, 1.0, size=rounded.shape).astype(np.float32)
    rough = cv2.GaussianBlur(noise, (0, 0), 1.8)
    dist = cv2.distanceTransform(rounded, cv2.DIST_L2, 3) - cv2.distanceTransform(
        1 - rounded, cv2.DIST_L2, 3
    )
    perturbed = ((dist + 0.42 * rough) > 0.0).astype(np.uint8)
    if bias_px > 0:
        bias_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * bias_px + 1, 2 * bias_px + 1)
        )
        perturbed = cv2.dilate(perturbed, bias_kernel)
    elif bias_px < 0:
        bias_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * abs(bias_px) + 1, 2 * abs(bias_px) + 1)
        )
        perturbed = cv2.erode(perturbed, bias_kernel)
    return perturbed


def _height_map(mask: np.ndarray) -> np.ndarray:
    """Convert a binary process mask into a rounded photoresist-like height field."""
    binary = (mask > 0).astype(np.uint8)
    dist_in = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    dist_out = cv2.distanceTransform(1 - binary, cv2.DIST_L2, 5)
    signed = dist_in - dist_out
    # Wide, rounded sidewalls so SEM shading reads as topography rather than outlines.
    height = 0.5 * (1.0 + np.tanh(signed / 3.8))
    height = cv2.GaussianBlur(height.astype(np.float32), (0, 0), 1.15)
    return np.clip(height, 0.0, 1.0).astype(np.float32)


def _low_frequency_field(
    shape: tuple[int, int], rng: np.random.Generator, sigma: float
) -> np.ndarray:
    noise = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
    field = cv2.GaussianBlur(noise, (0, 0), sigma)
    field -= float(field.mean())
    scale = float(np.max(np.abs(field))) + 1e-6
    return field / scale


def _surface_normals(
    height: np.ndarray, relief_px: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gy, gx = np.gradient(height * relief_px)
    nz = np.ones_like(height, dtype=np.float32)
    norm = np.sqrt(gx * gx + gy * gy + nz * nz)
    return (
        (-gx / norm).astype(np.float32),
        (-gy / norm).astype(np.float32),
        (nz / norm).astype(np.float32),
    )


def render_sem_image(height: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Render a soft topographic SEM image with directional shading and charging."""
    nx, ny, nz = _surface_normals(height, relief_px=11.0)
    light = np.array([-0.40, -0.58, 0.71], dtype=np.float32)
    light /= float(np.linalg.norm(light))
    lambert = np.clip(nx * light[0] + ny * light[1] + nz * light[2], 0.0, 1.0)

    # Lab SEM: bright field, raised resist with gentle NW highlights and SE shadows.
    image = 214.0 + 50.0 * (lambert - 0.76) - 8.0 * height
    slope = np.clip(1.0 - nz, 0.0, 1.0)
    image -= 12.0 * slope

    # Soft cast shadow down-right of raised features.
    shadow = _shift_channel(height, 2.8, 3.0)
    shadow = cv2.GaussianBlur(shadow.astype(np.float32), (0, 0), 2.7)
    image -= 28.0 * shadow * (1.0 - 0.46 * height)

    yy, xx = np.mgrid[: height.shape[0], : height.shape[1]].astype(np.float32)
    x_n = xx / max(height.shape[1] - 1, 1)
    y_n = yy / max(height.shape[0] - 1, 1)
    image += 8.0 * (0.50 - x_n)
    image += 6.0 * (0.40 - y_n)

    # Charging: a broad dark cloud over the right half of the device, as in the lab SEM.
    cx = 0.70 * height.shape[1]
    cy = 0.50 * height.shape[0]
    lobe = np.exp(
        -(((xx - cx) / (0.32 * height.shape[1])) ** 2 + ((yy - cy) / (0.38 * height.shape[0])) ** 2)
    )
    charging = np.clip(lobe, 0.0, 1.0)
    image -= 88.0 * charging * (1.0 - 0.50 * height)

    grain = rng.normal(0.0, 1.0, size=height.shape).astype(np.float32)
    image += 1.7 * cv2.GaussianBlur(grain, (0, 0), 0.65)
    image += 3.4 * _low_frequency_field(height.shape, rng, sigma=22.0)

    image = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 1.20)
    scan = rng.normal(0.0, 1.0, size=(height.shape[0], 1)).astype(np.float32)
    image += 1.1 * scan
    image = np.clip(image, 78.0, 242.0)
    poisson = rng.poisson(np.clip(image, 1.0, 255.0)).astype(np.float32)
    noisy = 0.72 * image + 0.28 * poisson
    noisy += rng.normal(0.0, 0.9, size=height.shape)
    gray = np.clip(noisy, 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _shift_channel(channel: np.ndarray, dx: float, dy: float) -> np.ndarray:
    matrix = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    return cv2.warpAffine(
        channel,
        matrix,
        (channel.shape[1], channel.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def render_phase_image(height: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Render a pale phase-contrast / DIC image with halo and chromatic edge fringes."""
    soft = cv2.GaussianBlur(height.astype(np.float32), (0, 0), 1.45)
    gy, gx = np.gradient(soft)
    theta = np.deg2rad(34.0)
    shear = np.cos(theta) * gx + np.sin(theta) * gy
    halo = soft - cv2.GaussianBlur(soft, (0, 0), 7.8)
    edge = np.hypot(gx, gy)
    edge_n = edge / (float(np.percentile(edge, 99.4)) + 1e-6)

    # Lab optical: pale field, brighter resist, phase halo, DIC, chromatic edges.
    gray = 185.0 + 18.0 * soft
    gray += 42.0 * np.tanh(6.6 * shear)
    gray += 50.0 * halo
    gray -= 15.0 * np.clip(edge_n, 0.0, 1.2)
    gray += 2.8 * _low_frequency_field(height.shape, rng, sigma=20.0)
    gray += 1.4 * _low_frequency_field(height.shape, rng, sigma=7.0)
    gray = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.10)
    gray = np.clip(gray, 124.0, 237.0)

    red = _shift_channel(gray, 2.6, 0.40)
    green = gray
    blue = _shift_channel(gray, -2.7, -0.45)
    color = np.stack([blue, green, red], axis=-1)
    # Match the lab optical channel balance: B > G > R, pale blue-lavender.
    color[:, :, 0] = np.clip(color[:, :, 0] + 24.0, 0, 255)
    color[:, :, 1] = np.clip(color[:, :, 1] + 1.0, 0, 255)
    color[:, :, 2] = np.clip(color[:, :, 2] - 8.0, 0, 255)
    noise = rng.normal(0.0, 1.1, size=color.shape).astype(np.float32)
    return np.clip(color + noise, 0, 255).astype(np.uint8)


def _apply_image_effects(
    image: np.ndarray,
    *,
    noise_sigma: float,
    blur_sigma: float,
    contrast: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply optional post-render noise, blur, and contrast changes."""
    out = image.astype(np.float32)
    if contrast != 1.0:
        out = (out - 128.0) * float(contrast) + 128.0
    if blur_sigma > 0.0:
        out = cv2.GaussianBlur(out, (0, 0), float(blur_sigma))
    if noise_sigma > 0.0:
        out = out + rng.normal(0.0, float(noise_sigma), size=out.shape).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def _warp_to_microscope(
    image: np.ndarray,
    pixel_to_gds_affine: np.ndarray,
    mode: MicroscopeMode,
    *,
    angle_deg: float | None = None,
    scale: float = 1.04,
    translation_px: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, float]:
    height, width = image.shape[:2]
    if angle_deg is None:
        angle_deg = 1.4 if mode == "sem" else 1.1
    theta = np.deg2rad(angle_deg)
    rot = np.array(
        [
            [scale * np.cos(theta), -scale * np.sin(theta)],
            [scale * np.sin(theta), scale * np.cos(theta)],
        ],
        dtype=np.float64,
    )
    corners = np.array(
        [[0.0, 0.0], [width - 1.0, 0.0], [0.0, height - 1.0], [width - 1.0, height - 1.0]],
        dtype=np.float64,
    )
    rotated = (rot @ corners.T).T
    pad = 36.0
    min_xy = rotated.min(axis=0)
    max_xy = rotated.max(axis=0)
    canvas_w = int(np.ceil(max_xy[0] - min_xy[0] + 2.0 * pad))
    canvas_h = int(np.ceil(max_xy[1] - min_xy[1] + 2.0 * pad))
    translation = np.array(
        [pad - min_xy[0] + float(translation_px[0]), pad - min_xy[1] + float(translation_px[1])],
        dtype=np.float64,
    )
    design_to_scope = np.array(
        [
            [rot[0, 0], rot[0, 1], translation[0]],
            [rot[1, 0], rot[1, 1], translation[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    scope_to_design = np.linalg.inv(design_to_scope)
    border: int | tuple[int, int, int] = (
        188 if image.ndim == 2 else ((214, 190, 181) if mode == "phase" else (214, 214, 214))
    )
    warped = cv2.warpAffine(
        image,
        design_to_scope[:2, :],
        (canvas_w, canvas_h),
        flags=cv2.INTER_LINEAR,
        borderValue=border,
    )
    mapped = (design_to_scope[:2, :2] @ corners.T).T + design_to_scope[:2, 2]
    xmin_c = max(0, int(np.floor(mapped[:, 0].min())) - 8)
    ymin_c = max(0, int(np.floor(mapped[:, 1].min())) - 8)
    xmax_c = min(canvas_w, int(np.ceil(mapped[:, 0].max())) + 8)
    ymax_c = min(canvas_h, int(np.ceil(mapped[:, 1].max())) + 8)
    warped = warped[ymin_c:ymax_c, xmin_c:xmax_c]
    crop = np.array(
        [[1.0, 0.0, float(xmin_c)], [0.0, 1.0, float(ymin_c)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    scope_h, scope_w = warped.shape[:2]
    out_w = max(1, scope_w // 2)
    out_h = max(1, scope_h // 2)
    warped = cv2.resize(
        warped,
        (out_w, out_h),
        interpolation=cv2.INTER_AREA,
    )
    downsample = np.array(
        [
            [scope_w / float(out_w), 0.0, 0.0],
            [0.0, scope_h / float(out_h), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    scope_to_gds = pixel_to_gds_affine @ scope_to_design @ crop @ downsample
    pixel_size_um = float(np.hypot(scope_to_gds[0, 0], scope_to_gds[1, 0]))
    return warped, scope_to_gds, pixel_size_um


def _write_config(
    path: Path,
    expected_size_px: float,
    with_fiducials: bool,
    pixel_size_um: float,
) -> None:
    payload = {
        "pixel_size_nm_per_px": round(float(pixel_size_um) * 1000.0, 3),
        "fiducial_spec": {
            "expected_size_px": round(float(expected_size_px), 2),
            "search_radius_px": round(float(max(24.0, 0.35 * expected_size_px)), 2),
            "min_contrast": 0.08,
            "min_score": 0.25,
            "max_detections": 3 if with_fiducials else 1,
            "expected_count": 3 if with_fiducials else 0,
            "corner_mode": "tl_bl_br" if with_fiducials else "none",
            "exclude_bottom_frac": 0.0,
        },
        "thresholds": {
            "binarization": 0.5,
            "xor_bias_step_nm": 2.0,
            "corner_window_px": 7.0,
            "ecc_refine": 0,
        },
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def generate_synthetic_demo(
    out_dir: Path,
    seed: int = 7,
    with_fiducials: bool = True,
    spec: SyntheticSpec | None = None,
) -> SyntheticDemo:
    """Generate a paired GDS layout plus SEM and phase-contrast microscope images."""
    settings = spec or SyntheticSpec(seed=seed, with_fiducials=with_fiducials)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gds_path = out_dir / "design.gds"
    fiducials = build_synthetic_layout(
        gds_path,
        with_fiducials=settings.with_fiducials,
        seed=settings.seed,
        with_landmarks=settings.with_landmarks,
    )

    rng = np.random.default_rng(settings.seed)
    raster_pixel_um = 0.04
    mask, pixel_to_gds = _raster_mask(gds_path, raster_pixel_um)
    process = _process_mask(mask, rng, bias_px=settings.bias_px)
    height = _height_map(process)

    sem_design = render_sem_image(height, rng)
    phase_design = render_phase_image(height, np.random.default_rng(settings.seed + 1))
    sem_image, sem_to_gds, sem_pixel_um = _warp_to_microscope(
        sem_design,
        pixel_to_gds,
        "sem",
        angle_deg=settings.sem_angle_deg,
        scale=settings.scale,
        translation_px=settings.translation_px,
    )
    phase_image, phase_to_gds, phase_pixel_um = _warp_to_microscope(
        phase_design,
        pixel_to_gds,
        "phase",
        angle_deg=settings.phase_angle_deg,
        scale=settings.scale,
        translation_px=settings.translation_px,
    )
    if settings.noise_sigma > 0.0 or settings.blur_sigma > 0.0 or settings.contrast != 1.0:
        sem_image = _apply_image_effects(
            sem_image,
            noise_sigma=settings.noise_sigma,
            blur_sigma=settings.blur_sigma,
            contrast=settings.contrast,
            rng=np.random.default_rng(settings.seed + 17),
        )
        phase_image = _apply_image_effects(
            phase_image,
            noise_sigma=settings.noise_sigma,
            blur_sigma=settings.blur_sigma,
            contrast=settings.contrast,
            rng=np.random.default_rng(settings.seed + 18),
        )

    sem_path = out_dir / "img_sem.png"
    phase_path = out_dir / "img_phase.png"
    cv2.imwrite(str(sem_path), sem_image)
    cv2.imwrite(str(phase_path), phase_image)

    expected_size_px = _FIDUCIAL_BOX_UM / max(sem_pixel_um, 1e-6)
    config_path = out_dir / "config.yaml"
    _write_config(
        config_path,
        expected_size_px,
        with_fiducials=settings.with_fiducials,
        pixel_size_um=sem_pixel_um,
    )

    fiducials_gds_path = out_dir / "fiducials_gds.csv"
    with fiducials_gds_path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("id,layout_x_um,layout_y_um\n")
        for fid, (x_um, y_um) in fiducials.items():
            handle.write(f"{fid},{x_um:.4f},{y_um:.4f}\n")

    landmarks = dict(_LANDMARKS_UM) if settings.with_landmarks else {}
    truth = {
        "has_fiducials": settings.with_fiducials,
        "has_landmarks": settings.with_landmarks,
        "fiducials_um": {key: [float(val[0]), float(val[1])] for key, val in fiducials.items()},
        "landmarks_um": {key: [float(val[0]), float(val[1])] for key, val in landmarks.items()},
        "landmark_size_um": _LANDMARK_SIZE_UM,
        "device_bbox_um": list(DEVICE_BBOX_UM),
        "fiducial_box_um": _FIDUCIAL_BOX_UM,
        "layout_bbox_um": list(_LAYOUT_BBOX_UM),
        "raster_pixel_um": raster_pixel_um,
        "design_pixel_to_gds": pixel_to_gds.tolist(),
        "sem_pixel_size_um": sem_pixel_um,
        "phase_pixel_size_um": phase_pixel_um,
        "sem_px_to_gds": sem_to_gds.tolist(),
        "phase_px_to_gds": phase_to_gds.tolist(),
        "spec": {
            "seed": settings.seed,
            "with_fiducials": settings.with_fiducials,
            "with_landmarks": settings.with_landmarks,
            "sem_angle_deg": settings.sem_angle_deg,
            "phase_angle_deg": settings.phase_angle_deg,
            "scale": settings.scale,
            "translation_px": list(settings.translation_px),
            "noise_sigma": settings.noise_sigma,
            "blur_sigma": settings.blur_sigma,
            "contrast": settings.contrast,
            "bias_px": settings.bias_px,
        },
    }
    if settings.write_truth_masks:
        cv2.imwrite(str(out_dir / "design_mask.png"), (mask > 0).astype(np.uint8) * 255)
        cv2.imwrite(str(out_dir / "process_mask.png"), (process > 0).astype(np.uint8) * 255)
        truth["design_mask"] = "design_mask.png"
        truth["process_mask"] = "process_mask.png"
    truth_path = out_dir / "truth.json"
    truth_path.write_text(json.dumps(truth, indent=2), encoding="utf-8")

    return SyntheticDemo(
        out_dir=out_dir,
        gds_path=gds_path,
        sem_image_path=sem_path,
        phase_image_path=phase_path,
        config_path=config_path,
        fiducials_gds_path=fiducials_gds_path,
        truth_path=truth_path,
        expected_size_px=float(expected_size_px),
        pixel_size_um=float(sem_pixel_um),
        has_fiducials=settings.with_fiducials,
    )
