"""Fiducial-free registration from microscope structure to GDS contours."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from optgdsmet.gds.rasterize import compute_bbox_from_polygons, rasterize_polygons
from optgdsmet.registration.alignment import warp_image_to_gds
from optgdsmet.registration.quality import measure_overlay_quality

LOGGER = logging.getLogger(__name__)

PolygonArray = np.ndarray
BBoxUm = tuple[float, float, float, float]


@dataclass(frozen=True)
class ContourRegistrationResult:
    """Affine transform estimated from design/image contours."""

    transform_px_to_um: np.ndarray
    score: float
    method: str
    median_chamfer_px: float


def _as_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError("image must be grayscale or BGR/BGRA")
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def structure_map(image: np.ndarray) -> np.ndarray:
    """Return a contrast-normalized edge-strength map."""
    gray = _as_gray(image)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    normalized = clahe.apply(gray)
    blurred = cv2.GaussianBlur(normalized, (0, 0), 1.1)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    scale = float(np.percentile(mag, 99.0)) + 1e-6
    return np.clip(mag / scale, 0.0, 1.0).astype(np.float32)


def directionality_channels(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return sign-invariant directionality channels from doubled gradient angles.

    Doubling the gradient angle makes light-to-dark and dark-to-light edges
    equivalent, which is the representation used for CAD/SEM registration in
    US 2016/0035076.
    """
    gray = _as_gray(image)
    blurred = cv2.GaussianBlur(gray, (0, 0), 1.1)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    angle = np.arctan2(gy, gx)
    scale = float(np.percentile(mag, 99.0)) + 1e-6
    weight = np.clip(mag / scale, 0.0, 1.0)
    return (weight * np.cos(2.0 * angle)).astype(np.float32), (
        weight * np.sin(2.0 * angle)
    ).astype(np.float32)


def _content_bbox(mask: np.ndarray, min_value: float = 0.40) -> tuple[int, int, int, int]:
    binary = (mask >= min_value).astype(np.uint8)
    if int(np.count_nonzero(binary)) < 32:
        binary = (mask >= max(0.08, 0.45 * float(mask.max()))).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n_labels > 1:
        keep = np.zeros_like(binary)
        min_area = max(24, int(0.002 * binary.size))
        for idx in range(1, n_labels):
            if int(stats[idx, cv2.CC_STAT_AREA]) >= min_area:
                keep[labels == idx] = 1
        if int(np.count_nonzero(keep)) >= 32:
            binary = keep
    ys, xs = np.where(binary > 0)
    if xs.size == 0:
        height, width = mask.shape[:2]
        return 0, 0, width - 1, height - 1
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _design_content_bbox_um(polygons: list[PolygonArray]) -> BBoxUm:
    return compute_bbox_from_polygons(polygons, margin_um=0.0)


def paint_design_in_image_frame(
    polygons: list[PolygonArray],
    image_shape: tuple[int, int],
    image_center_px: tuple[float, float],
    design_center_um: tuple[float, float],
    um_per_px: float,
    angle_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize design polygons into an image-sized canvas.

    Returns the canvas mask and the canvas-pixel to GDS-micron affine.
    """
    height, width = image_shape
    canvas = np.zeros((height, width), dtype=np.uint8)
    theta = np.deg2rad(angle_deg)
    cos_t = float(np.cos(theta))
    sin_t = float(np.sin(theta))
    cx_img, cy_img = image_center_px
    cx_um, cy_um = design_center_um
    px_per_um = 1.0 / um_per_px

    for polygon in polygons:
        pts = np.asarray(polygon, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
            continue
        dx = pts[:, 0] - cx_um
        dy = pts[:, 1] - cy_um
        xr = cos_t * dx - sin_t * dy
        yr = sin_t * dx + cos_t * dy
        cols = cx_img + xr * px_per_um
        rows = cy_img - yr * px_per_um
        contour = np.round(np.column_stack([cols, rows])).astype(np.int32)
        cv2.fillPoly(canvas, [contour], color=1)

    # canvas px -> um, inverse of the painting map at angle 0; rotation is
    # applied later by ECC/search rather than baked into this helper's inverse
    # when angle is non-zero. Build the exact inverse affine.
    rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float64)
    # [x_um - cx_um, y_um - cy_um] = rot^{-1} @ [ (x-cx)*um_per_px, -(y-cy)*um_per_px ]
    image_to_local = np.array(
        [[um_per_px, 0.0, -cx_img * um_per_px], [0.0, -um_per_px, cy_img * um_per_px]],
        dtype=np.float64,
    )
    local = np.eye(3, dtype=np.float64)
    local[:2, :2] = rot.T
    canvas_to_um = np.eye(3, dtype=np.float64)
    canvas_to_um[:2, :] = image_to_local
    canvas_to_um = np.array(
        [[1.0, 0.0, cx_um], [0.0, 1.0, cy_um], [0.0, 0.0, 1.0]], dtype=np.float64
    ) @ local @ canvas_to_um
    return canvas, canvas_to_um


def _phase_correlation_shift(reference: np.ndarray, moving: np.ndarray) -> tuple[float, float, float]:
    ref = reference.astype(np.float32)
    mov = moving.astype(np.float32)
    window = cv2.createHanningWindow((ref.shape[1], ref.shape[0]), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(ref, mov, window)
    return float(dx), float(dy), float(response)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    aa = a.astype(np.float32).ravel()
    bb = b.astype(np.float32).ravel()
    aa = aa - float(aa.mean())
    bb = bb - float(bb.mean())
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb)) + 1e-6
    return float(np.dot(aa, bb) / denom)


def estimate_coarse_transform(
    image: np.ndarray,
    polygons: list[PolygonArray],
    max_side_px: int = 512,
) -> tuple[np.ndarray, float]:
    """Estimate a coarse pixel-to-micron similarity from content boxes and rotation search."""
    gray = _as_gray(image)
    height, width = gray.shape
    scale = 1.0
    longest = max(height, width)
    if longest > max_side_px:
        scale = float(max_side_px) / float(longest)
        gray = cv2.resize(
            gray,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    image_map = structure_map(gray)
    x0, y0, x1, y1 = _content_bbox(image_map)
    image_center = (0.5 * (x0 + x1), 0.5 * (y0 + y1))
    image_span = max(float(x1 - x0), float(y1 - y0), 1.0)

    design_bbox = _design_content_bbox_um(polygons)
    design_center = (
        0.5 * (design_bbox[0] + design_bbox[2]),
        0.5 * (design_bbox[1] + design_bbox[3]),
    )
    design_span = max(design_bbox[2] - design_bbox[0], design_bbox[3] - design_bbox[1], 1e-6)
    um_per_px = design_span / image_span

    best_score = -1.0
    best_transform = np.eye(3, dtype=np.float64)
    image_dir_x, image_dir_y = directionality_channels(gray)
    image_dir = cv2.magnitude(image_dir_x, image_dir_y)

    for angle in np.linspace(-8.0, 8.0, 17):
        for scale_mul in (0.90, 0.94, 0.97, 1.0, 1.03, 1.06, 1.10):
            canvas, canvas_to_um = paint_design_in_image_frame(
                polygons=polygons,
                image_shape=image_map.shape,
                image_center_px=image_center,
                design_center_um=design_center,
                um_per_px=um_per_px * scale_mul,
                angle_deg=float(angle),
            )
            design_map = structure_map((canvas * 255).astype(np.uint8))
            dx, dy, response = _phase_correlation_shift(design_map, image_dir)
            shifted = cv2.warpAffine(
                image_dir,
                np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32),
                (image_dir.shape[1], image_dir.shape[0]),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
            score = 0.65 * _ncc(design_map, shifted) + 0.35 * max(response, 0.0)
            if score > best_score:
                best_score = score
                shift = np.array(
                    [[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
                # image px -> canvas px via inverse of the measured shift of image vs design
                best_transform = canvas_to_um @ np.linalg.inv(shift)

    if scale != 1.0:
        # Small-image pixels are original pixels multiplied by `scale`.
        scaled = best_transform.copy()
        scaled[0, 0] *= scale
        scaled[0, 1] *= scale
        scaled[1, 0] *= scale
        scaled[1, 1] *= scale
        best_transform = scaled

    return best_transform, float(best_score)


def _gds_pixel_to_um(bbox_um: BBoxUm, pixel_size_um: float) -> np.ndarray:
    xmin, _, _, ymax = bbox_um
    return np.array(
        [
            [pixel_size_um, 0.0, xmin + 0.5 * pixel_size_um],
            [0.0, -pixel_size_um, ymax - 0.5 * pixel_size_um],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def refine_transform_with_ecc_structure(
    image: np.ndarray,
    transform_px_to_um: np.ndarray,
    design_mask: np.ndarray,
    bbox_um: BBoxUm,
    pixel_size_um: float,
) -> tuple[np.ndarray, float]:
    """Refine an affine transform by ECC on structure maps in the GDS frame."""
    warped = warp_image_to_gds(
        image=image,
        transform_px_to_um=transform_px_to_um,
        bbox_um=bbox_um,
        pixel_size_um=pixel_size_um,
    ).warped_image
    moving = structure_map(warped)
    template = structure_map((design_mask > 0).astype(np.uint8) * 255)
    warp_ecc = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
    try:
        cc, warp_ecc = cv2.findTransformECC(
            templateImage=template,
            inputImage=moving,
            warpMatrix=warp_ecc,
            motionType=cv2.MOTION_AFFINE,
            criteria=criteria,
            inputMask=None,
            gaussFiltSize=5,
        )
    except cv2.error as exc:
        LOGGER.warning("Contour ECC refinement failed: %s", exc)
        return transform_px_to_um.copy(), float("nan")

    ecc_h = np.eye(3, dtype=np.float64)
    ecc_h[:2, :] = warp_ecc.astype(np.float64)
    gds_pixel_to_um = _gds_pixel_to_um(bbox_um, pixel_size_um)
    um_to_gds_pixel = np.linalg.inv(gds_pixel_to_um)

    def _compose(ecc_matrix: np.ndarray) -> np.ndarray:
        return gds_pixel_to_um @ ecc_matrix @ um_to_gds_pixel @ transform_px_to_um

    candidate_a = _compose(ecc_h)
    candidate_b = _compose(np.linalg.inv(ecc_h))

    def _score(transform: np.ndarray) -> float:
        warped_c = warp_image_to_gds(
            image=image,
            transform_px_to_um=transform,
            bbox_um=bbox_um,
            pixel_size_um=pixel_size_um,
        ).warped_image
        return _ncc(structure_map(warped_c), template)

    refined = candidate_a if _score(candidate_a) >= _score(candidate_b) else candidate_b
    return refined, float(cc)


def refine_transform_with_chamfer(
    image: np.ndarray,
    transform_px_to_um: np.ndarray,
    design_mask: np.ndarray,
    bbox_um: BBoxUm,
    pixel_size_um: float,
    max_samples: int = 900,
) -> tuple[np.ndarray, float]:
    """Refine an affine transform by chamfer matching design edges to image edges."""
    warped = warp_image_to_gds(
        image=image,
        transform_px_to_um=transform_px_to_um,
        bbox_um=bbox_um,
        pixel_size_um=pixel_size_um,
    ).warped_image
    gray = _as_gray(warped)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    blurred = cv2.GaussianBlur(clahe.apply(gray), (0, 0), 1.0)
    high = float(np.percentile(cv2.magnitude(
        cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3),
    ), 92.0))
    high = max(high, 8.0)
    image_edges = cv2.Canny(blurred, threshold1=0.45 * high, threshold2=high, L2gradient=True)
    if int(np.count_nonzero(image_edges)) < 32:
        return transform_px_to_um.copy(), float("nan")
    dist = cv2.distanceTransform((image_edges == 0).astype(np.uint8), cv2.DIST_L2, 3)

    design_edges = cv2.morphologyEx(
        (design_mask > 0).astype(np.uint8) * 255,
        cv2.MORPH_GRADIENT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    ys, xs = np.where(design_edges > 0)
    if xs.size < 16:
        return transform_px_to_um.copy(), float("nan")
    step = max(1, int(np.ceil(xs.size / max_samples)))
    pts = np.column_stack([xs[::step], ys[::step]]).astype(np.float64)

    gds_pixel_to_um = _gds_pixel_to_um(bbox_um, pixel_size_um)
    um_to_gds_pixel = np.linalg.inv(gds_pixel_to_um)
    height, width = dist.shape

    def _unpack(params: np.ndarray) -> np.ndarray:
        matrix = np.eye(3, dtype=np.float64)
        matrix[0, 0] = 1.0 + params[0]
        matrix[0, 1] = params[1]
        matrix[0, 2] = params[2]
        matrix[1, 0] = params[3]
        matrix[1, 1] = 1.0 + params[4]
        matrix[1, 2] = params[5]
        return matrix

    def _residuals(params: np.ndarray) -> np.ndarray:
        delta = _unpack(params)
        mapped = (delta[:2, :2] @ pts.T).T + delta[:2, 2]
        cols = np.clip(mapped[:, 0], 0, width - 1).astype(np.float32)
        rows = np.clip(mapped[:, 1], 0, height - 1).astype(np.float32)
        sampled = cv2.remap(
            dist,
            cols.reshape(1, -1),
            rows.reshape(1, -1),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return sampled.reshape(-1).astype(np.float64)

    fit = least_squares(_residuals, np.zeros(6, dtype=np.float64), method="trf", loss="soft_l1")
    delta = _unpack(fit.x)
    refined = gds_pixel_to_um @ delta @ um_to_gds_pixel @ transform_px_to_um
    median = float(np.median(_residuals(fit.x)))
    return refined, median


def register_fiducial_free(
    image: np.ndarray,
    polygons: list[PolygonArray],
    bbox_um: BBoxUm,
    pixel_size_um: float,
    initial_transform_px_to_um: np.ndarray | None = None,
) -> ContourRegistrationResult:
    """Register a microscope image to GDS using contours, with optional coarse init."""
    design = rasterize_polygons(polygons, pixel_size_um=pixel_size_um, bbox_um=bbox_um)
    if initial_transform_px_to_um is None:
        transform, coarse_score = estimate_coarse_transform(image, polygons)
        method = "contour"
    else:
        transform = np.asarray(initial_transform_px_to_um, dtype=np.float64)
        coarse_score = float("nan")
        method = "fiducial+contour"

    def _overlay_quality(candidate: np.ndarray) -> tuple[float, float]:
        warped = warp_image_to_gds(
            image=image,
            transform_px_to_um=candidate,
            bbox_um=bbox_um,
            pixel_size_um=pixel_size_um,
        ).warped_image
        quality = measure_overlay_quality(warped, design.mask, pixel_size_um)
        return float(quality.median_edge_residual_um), float(quality.p95_edge_residual_um)

    def _is_better(candidate: tuple[float, float], current: tuple[float, float]) -> bool:
        cand_median, cand_p95 = candidate
        best_median, best_p95 = current
        if not np.isfinite(cand_median):
            return False
        if not np.isfinite(best_median):
            return True
        # SEM rims sit slightly outside the GDS edge, so a lower p95 is a better
        # alignment signal than a small median change.
        if (
            np.isfinite(cand_p95)
            and np.isfinite(best_p95)
            and cand_p95 < best_p95 - 1e-6
            and cand_median <= best_median + 0.08
        ):
            return True
        if cand_median < best_median - 1e-6 and (
            not np.isfinite(cand_p95)
            or not np.isfinite(best_p95)
            or cand_p95 <= best_p95 + 0.05
        ):
            return True
        return bool(
            abs(cand_median - best_median) <= 1e-6
            and np.isfinite(cand_p95)
            and (not np.isfinite(best_p95) or cand_p95 <= best_p95 + 1e-6)
        )

    best = transform
    best_quality = _overlay_quality(best)

    ecc_transform, ecc_cc = refine_transform_with_ecc_structure(
        image=image,
        transform_px_to_um=best,
        design_mask=design.mask,
        bbox_um=bbox_um,
        pixel_size_um=pixel_size_um,
    )
    if np.isfinite(ecc_cc):
        ecc_quality = _overlay_quality(ecc_transform)
        if _is_better(ecc_quality, best_quality):
            best = ecc_transform
            best_quality = ecc_quality

    chamfer_transform, chamfer_px = refine_transform_with_chamfer(
        image=image,
        transform_px_to_um=best,
        design_mask=design.mask,
        bbox_um=bbox_um,
        pixel_size_um=pixel_size_um,
    )
    if np.isfinite(chamfer_px):
        chamfer_quality = _overlay_quality(chamfer_transform)
        if _is_better(chamfer_quality, best_quality):
            best = chamfer_transform
            best_quality = chamfer_quality

    score = float(ecc_cc) if np.isfinite(ecc_cc) else float(coarse_score)
    return ContourRegistrationResult(
        transform_px_to_um=best,
        score=score,
        method=method,
        median_chamfer_px=float(chamfer_px),
    )
