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
_LAYOUT_BBOX_UM = (0.0, 0.0, 80.0, 60.0)
_FIDUCIALS_UM = {
    "TL": (10.0, 50.0),
    "BL": (10.0, 10.0),
    "BR": (70.0, 10.0),
}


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


def _ellipse(gf: Any, center: tuple[float, float], radii: tuple[float, float]) -> Any:
    component = gf.Component()
    theta = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    points = [
        (center[0] + radii[0] * float(np.cos(t)), center[1] + radii[1] * float(np.sin(t)))
        for t in theta
    ]
    component.add_polygon(points, layer=_LAYER)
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


def build_synthetic_layout(
    gds_path: Path, with_fiducials: bool = True
) -> dict[str, tuple[float, float]]:
    """Write a gdsfactory layout with a simple device and optional corner fiducials."""
    gf = _require_gdsfactory()
    layout = gf.Component(f"OPTGDSMET_SYNTH_{uuid.uuid4().hex[:10]}")
    fiducials: dict[str, tuple[float, float]] = {}
    if with_fiducials:
        for name, center in _FIDUCIALS_UM.items():
            _add_cross_in_box(gf, layout, center)
            fiducials[name] = center

    layout.add_ref(_rectangle(gf, 22.0, 24.0, 58.0, 28.0))
    layout.add_ref(_rectangle(gf, 22.0, 32.0, 40.0, 36.0))
    layout.add_ref(_rectangle(gf, 43.0, 32.0, 58.0, 36.0))
    layout.add_ref(_rectangle(gf, 26.0, 40.0, 30.0, 46.0))
    layout.add_ref(_rectangle(gf, 34.0, 40.0, 38.0, 46.0))
    layout.add_ref(_rectangle(gf, 42.0, 40.0, 54.0, 44.0))
    layout.add_ref(_ellipse(gf, (48.0, 18.0), (6.5, 3.2)))
    layout.add_ref(_ellipse(gf, (30.0, 18.5), (3.0, 3.0)))

    gds_path.parent.mkdir(parents=True, exist_ok=True)
    layout.write_gds(gds_path)
    return fiducials


def _raster_mask(gds_path: Path, pixel_size_um: float) -> tuple[np.ndarray, np.ndarray]:
    polygons = read_gds_polygons(gds_path)
    bbox = compute_bbox_from_polygons(polygons, margin_um=4.0)
    raster = rasterize_polygons(polygons, pixel_size_um=pixel_size_um, bbox_um=bbox)
    return raster.mask.astype(np.uint8), raster.pixel_to_gds_affine


def _process_mask(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply lithography-like bias, corner rounding, and line-edge roughness."""
    binary = (mask > 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    rounded = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    rounded = cv2.morphologyEx(rounded, cv2.MORPH_OPEN, kernel)

    noise = rng.normal(0.0, 1.0, size=rounded.shape).astype(np.float32)
    rough = cv2.GaussianBlur(noise, (0, 0), 1.6)
    dist = cv2.distanceTransform(rounded, cv2.DIST_L2, 3) - cv2.distanceTransform(
        1 - rounded, cv2.DIST_L2, 3
    )
    perturbed = (dist + 0.55 * rough) > 0.0
    return perturbed.astype(np.uint8)


def _height_map(mask: np.ndarray) -> np.ndarray:
    """Convert a binary process mask into a smooth topographic height field."""
    binary = (mask > 0).astype(np.uint8)
    dist_in = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    dist_out = cv2.distanceTransform(1 - binary, cv2.DIST_L2, 5)
    signed = dist_in - dist_out
    # Soft sidewalls: a few pixels of slope rather than a binary step.
    height = 0.5 * (1.0 + np.tanh(signed / 2.4))
    height = cv2.GaussianBlur(height.astype(np.float32), (0, 0), 0.85)
    return np.clip(height, 0.0, 1.0).astype(np.float32)


def _low_frequency_field(
    shape: tuple[int, int], rng: np.random.Generator, sigma: float
) -> np.ndarray:
    noise = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
    field = cv2.GaussianBlur(noise, (0, 0), sigma)
    field -= float(field.mean())
    scale = float(np.max(np.abs(field))) + 1e-6
    return field / scale


def _surface_normals(height: np.ndarray, relief_px: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gy, gx = np.gradient(height * relief_px)
    nz = np.ones_like(height, dtype=np.float32)
    norm = np.sqrt(gx * gx + gy * gy + nz * nz)
    return (-gx / norm).astype(np.float32), (-gy / norm).astype(np.float32), (nz / norm).astype(np.float32)


def render_sem_image(height: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Render a topographic SEM image with edge yield, shading, grain, and charging."""
    nx, ny, nz = _surface_normals(height, relief_px=16.0)
    light = np.array([-0.48, -0.62, 0.62], dtype=np.float32)
    light /= float(np.linalg.norm(light))
    lambert = np.clip(nx * light[0] + ny * light[1] + nz * light[2], 0.0, 1.0)
    se_yield = 1.0 / np.clip(nz, 0.22, 1.0)

    # Topographic SEM: bright sidewalls, material contrast in patterned interiors, soft shadows.
    image = 176.0 + 92.0 * (lambert - 0.70) + 58.0 * (se_yield - 1.0) - 28.0 * height
    bloom = cv2.GaussianBlur((se_yield - 1.0).astype(np.float32), (0, 0), 1.7)
    image += 34.0 * bloom
    shadow = cv2.GaussianBlur(np.clip(-nx * 0.45 - ny * 0.65, 0.0, 1.0) * (1.0 - nz), (0, 0), 2.4)
    image -= 34.0 * shadow

    grain = rng.normal(0.0, 1.0, size=height.shape).astype(np.float32)
    image += 5.2 * cv2.GaussianBlur(grain, (0, 0), 0.7)
    image += 11.0 * _low_frequency_field(height.shape, rng, sigma=18.0)

    yy, xx = np.mgrid[: height.shape[0], : height.shape[1]].astype(np.float32)
    # Gentle collector illumination falloff across the field.
    image += 10.0 * (0.55 - xx / max(height.shape[1] - 1, 1))
    image += 6.0 * (yy / max(height.shape[0] - 1, 1) - 0.45)

    # Charging: a soft dark lobe on the right of the field, as in the lab SEM.
    cx = 0.64 * height.shape[1]
    cy = 0.40 * height.shape[0]
    charging = np.exp(
        -(
            ((xx - cx) / (0.24 * height.shape[1])) ** 2
            + ((yy - cy) / (0.28 * height.shape[0])) ** 2
        )
    )
    image -= 30.0 * charging * (0.25 + 0.75 * np.clip(height + 0.35 * (se_yield - 1.0), 0.0, 1.0))

    image = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 1.15)
    scan = rng.normal(0.0, 1.0, size=(height.shape[0], 1)).astype(np.float32)
    image += 2.1 * scan
    image = np.clip(image, 1.0, 255.0)
    poisson = rng.poisson(np.clip(image, 1.0, 255.0)).astype(np.float32)
    noisy = 0.58 * poisson + 0.42 * image
    noisy += rng.normal(0.0, 1.8, size=height.shape)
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
    """Render a cross-phase / DIC-like image with halo and chromatic edge fringes."""
    gy, gx = np.gradient(height)
    theta = np.deg2rad(32.0)
    shear = np.cos(theta) * gx + np.sin(theta) * gy
    edge = np.hypot(gx, gy)
    edge_n = edge / (float(np.percentile(edge, 99.2)) + 1e-6)
    halo = height - cv2.GaussianBlur(height, (0, 0), 8.5)
    gray = 168.0 + 22.0 * height - 78.0 * np.clip(edge_n, 0.0, 1.5)
    gray += 62.0 * np.tanh(6.2 * shear)
    gray += 40.0 * halo
    gray += 9.0 * _low_frequency_field(height.shape, rng, sigma=18.0)
    gray += 4.5 * _low_frequency_field(height.shape, rng, sigma=6.0)
    gray = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 0.8)
    gray = np.clip(gray, 1.0, 255.0)

    red = _shift_channel(gray, 2.4, 0.45)
    green = gray
    blue = _shift_channel(gray, -2.6, -0.50)
    color = np.stack([blue, green, red], axis=-1)
    # Pale blue-lavender background like the lab optical image.
    color[:, :, 0] = np.clip(color[:, :, 0] + 22.0, 0, 255)
    color[:, :, 1] = np.clip(color[:, :, 1] + 8.0, 0, 255)
    color[:, :, 2] = np.clip(color[:, :, 2] - 8.0, 0, 255)
    noise = rng.normal(0.0, 1.8, size=color.shape).astype(np.float32)
    return np.clip(color + noise, 0, 255).astype(np.uint8)


def _warp_to_microscope(
    image: np.ndarray,
    pixel_to_gds_affine: np.ndarray,
    mode: MicroscopeMode,
) -> tuple[np.ndarray, np.ndarray, float]:
    height, width = image.shape[:2]
    angle_deg = 1.4 if mode == "sem" else 1.1
    scale = 1.04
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
    translation = np.array([pad - min_xy[0], pad - min_xy[1]], dtype=np.float64)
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
        188 if image.ndim == 2 else ((196, 184, 168) if mode == "phase" else (186, 186, 186))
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


def _write_config(path: Path, expected_size_px: float, with_fiducials: bool) -> None:
    payload = {
        "pixel_size_nm_per_px": 40.0,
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
) -> SyntheticDemo:
    """Generate a paired GDS layout plus SEM and phase-contrast microscope images."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gds_path = out_dir / "design.gds"
    fiducials = build_synthetic_layout(gds_path, with_fiducials=with_fiducials)

    rng = np.random.default_rng(seed)
    raster_pixel_um = 0.04
    mask, pixel_to_gds = _raster_mask(gds_path, raster_pixel_um)
    process = _process_mask(mask, rng)
    height = _height_map(process)

    sem_design = render_sem_image(height, rng)
    phase_design = render_phase_image(height, np.random.default_rng(seed + 1))
    sem_image, sem_to_gds, sem_pixel_um = _warp_to_microscope(sem_design, pixel_to_gds, "sem")
    phase_image, phase_to_gds, phase_pixel_um = _warp_to_microscope(
        phase_design, pixel_to_gds, "phase"
    )

    sem_path = out_dir / "img_sem.png"
    phase_path = out_dir / "img_phase.png"
    cv2.imwrite(str(sem_path), sem_image)
    cv2.imwrite(str(phase_path), phase_image)

    expected_size_px = _FIDUCIAL_BOX_UM / max(sem_pixel_um, 1e-6)
    config_path = out_dir / "config.yaml"
    _write_config(config_path, expected_size_px, with_fiducials=with_fiducials)

    fiducials_gds_path = out_dir / "fiducials_gds.csv"
    with fiducials_gds_path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("id,layout_x_um,layout_y_um\n")
        for fid, (x_um, y_um) in fiducials.items():
            handle.write(f"{fid},{x_um:.4f},{y_um:.4f}\n")

    truth = {
        "has_fiducials": with_fiducials,
        "fiducials_um": {key: [float(val[0]), float(val[1])] for key, val in fiducials.items()},
        "fiducial_box_um": _FIDUCIAL_BOX_UM,
        "layout_bbox_um": list(_LAYOUT_BBOX_UM),
        "sem_pixel_size_um": sem_pixel_um,
        "phase_pixel_size_um": phase_pixel_um,
        "sem_px_to_gds": sem_to_gds.tolist(),
        "phase_px_to_gds": phase_to_gds.tolist(),
    }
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
        has_fiducials=with_fiducials,
    )
