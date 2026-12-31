"""Affine registration from image pixels to GDS microns."""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class FiducialTable:
    """Named XY point table."""

    ids: list[str]
    points: np.ndarray


@dataclass(frozen=True)
class MatchedFiducials:
    """Matched fiducial correspondences used for registration."""

    ids: list[str]
    image_px: np.ndarray
    gds_um: np.ndarray


@dataclass(frozen=True)
class ResidualSummary:
    """Residual vectors and aggregate error for fitted transform."""

    ids: list[str]
    predicted_um: np.ndarray
    residuals_um: np.ndarray
    rms_um: float
    rms_inliers_um: float = float("nan")
    """RMS residual computed only over RANSAC inlier points (preferred quality metric)."""


@dataclass(frozen=True)
class RegistrationFit:
    """Estimated affine transform and diagnostics."""

    transform_px_to_um: np.ndarray
    inlier_mask: np.ndarray
    residuals: ResidualSummary


@dataclass(frozen=True)
class WarpResult:
    """Warped image in GDS frame with output metadata."""

    warped_image: np.ndarray
    bbox_um: tuple[float, float, float, float]
    pixel_size_um: float


LOGGER = logging.getLogger(__name__)
_CORNER_LABELS = ("TL", "TR", "BL", "BR")


def _select_xy_columns(fieldnames: list[str]) -> tuple[str, str]:
    x_candidates = ["x_px", "image_x_px", "x_um", "layout_x_um", "x"]
    y_candidates = ["y_px", "image_y_px", "y_um", "layout_y_um", "y"]
    x_col = next((name for name in x_candidates if name in fieldnames), None)
    y_col = next((name for name in y_candidates if name in fieldnames), None)
    if x_col is None or y_col is None:
        raise ValueError(
            f"CSV must contain X/Y columns from {x_candidates} and {y_candidates}. Found: {fieldnames}"
        )
    return x_col, y_col


def load_fiducials_csv(path: str | Path, min_points: int = 3) -> FiducialTable:
    """Load fiducials CSV and normalize to (id, x, y)."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise ValueError(f"Fiducials CSV does not exist: {csv_path}")

    ids: list[str] = []
    points: list[tuple[float, float]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header row: {csv_path}")
        x_col, y_col = _select_xy_columns(reader.fieldnames)
        has_id = "id" in reader.fieldnames

        for idx, row in enumerate(reader):
            try:
                x = float(row[x_col])
                y = float(row[y_col])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid numeric row in {csv_path}: row {idx + 2}") from exc
            ids.append(str(row["id"]) if has_id and row.get("id") not in (None, "") else str(idx))
            points.append((x, y))

    if len(points) < int(min_points):
        raise ValueError(
            f"Need at least {int(min_points)} fiducials for affine registration. File: {csv_path}"
        )

    return FiducialTable(ids=ids, points=np.asarray(points, dtype=np.float64))


def _match_by_id(px_table: FiducialTable, gds_table: FiducialTable) -> MatchedFiducials | None:
    px_index = {fid: i for i, fid in enumerate(px_table.ids)}
    gds_index = {fid: i for i, fid in enumerate(gds_table.ids)}
    common = sorted(set(px_index).intersection(gds_index))
    if len(common) < 3:
        return None

    px_idx = [px_index[fid] for fid in common]
    gds_idx = [gds_index[fid] for fid in common]
    return MatchedFiducials(
        ids=common,
        image_px=px_table.points[px_idx],
        gds_um=gds_table.points[gds_idx],
    )


def _infer_corner_indices(points: np.ndarray) -> dict[str, int]:
    """Infer TL/TR/BL/BR indices from point cloud extents in Cartesian coordinates."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
        raise ValueError("points must be Nx2 with N>=3")

    min_x = float(np.min(pts[:, 0]))
    max_x = float(np.max(pts[:, 0]))
    min_y = float(np.min(pts[:, 1]))
    max_y = float(np.max(pts[:, 1]))
    targets = {
        "TL": np.array([min_x, max_y], dtype=np.float64),
        "TR": np.array([max_x, max_y], dtype=np.float64),
        "BL": np.array([min_x, min_y], dtype=np.float64),
        "BR": np.array([max_x, min_y], dtype=np.float64),
    }

    available = set(range(pts.shape[0]))
    mapping: dict[str, int] = {}
    for label in _CORNER_LABELS:
        if not available:
            break
        target = targets[label]
        best_idx = min(
            available,
            key=lambda i: float(np.hypot(pts[i, 0] - target[0], pts[i, 1] - target[1])),
        )
        mapping[label] = int(best_idx)
        available.remove(best_idx)
    return mapping


def _match_by_corner_labels(
    px_table: FiducialTable, gds_table: FiducialTable
) -> MatchedFiducials | None:
    """Match when image CSV provides TL/BL/BR-like labels but GDS uses generic IDs."""
    px_index = {str(fid).strip().upper(): i for i, fid in enumerate(px_table.ids)}
    if not {"TL", "BL", "BR"}.issubset(px_index):
        return None

    gds_corner_idx = _infer_corner_indices(gds_table.points)
    if not {"TL", "BL", "BR"}.issubset(gds_corner_idx):
        return None

    labels = ["TL", "BL", "BR"]
    px_idx = [px_index[label] for label in labels]
    g_idx = [gds_corner_idx[label] for label in labels]
    return MatchedFiducials(
        ids=labels,
        image_px=px_table.points[px_idx],
        gds_um=gds_table.points[g_idx],
    )


def _match_by_order(px_table: FiducialTable, gds_table: FiducialTable) -> MatchedFiducials:
    n = min(px_table.points.shape[0], gds_table.points.shape[0])
    ids = [f"pair_{i}" for i in range(n)]
    return MatchedFiducials(ids=ids, image_px=px_table.points[:n], gds_um=gds_table.points[:n])


def _scaled_points(points: np.ndarray) -> np.ndarray:
    center = points.mean(axis=0)
    centered = points - center
    radius = float(np.sqrt(np.mean(np.sum(centered**2, axis=1))))
    scale = radius if radius > 1e-9 else 1.0
    return centered / scale


def _match_by_hungarian(
    px_table: FiducialTable, gds_table: FiducialTable, gate: float
) -> MatchedFiducials:
    px_n = _scaled_points(px_table.points)
    gds_n = _scaled_points(gds_table.points)

    cost = np.linalg.norm(px_n[:, None, :] - gds_n[None, :, :], axis=2)
    row_ind, col_ind = linear_sum_assignment(cost)
    keep = cost[row_ind, col_ind] <= gate

    if int(np.sum(keep)) < 3:
        raise ValueError("Hungarian matching found fewer than 3 gated correspondences.")

    px_idx = row_ind[keep]
    gds_idx = col_ind[keep]
    ids = [f"pair_{i}" for i in range(len(px_idx))]
    return MatchedFiducials(
        ids=ids, image_px=px_table.points[px_idx], gds_um=gds_table.points[gds_idx]
    )


def _match_by_nearest(
    px_table: FiducialTable, gds_table: FiducialTable, gate: float
) -> MatchedFiducials:
    px_n = _scaled_points(px_table.points)
    gds_n = _scaled_points(gds_table.points)

    tree = cKDTree(gds_n)
    dist, idx = tree.query(px_n, k=1)

    used: set[int] = set()
    selected: list[tuple[int, int]] = []
    for px_i in np.argsort(dist):
        g_i = int(idx[px_i])
        if g_i in used or float(dist[px_i]) > gate:
            continue
        used.add(g_i)
        selected.append((int(px_i), g_i))

    if len(selected) < 3:
        raise ValueError("Nearest-neighbor matching found fewer than 3 gated correspondences.")

    px_idx = np.array([s[0] for s in selected], dtype=int)
    gds_idx = np.array([s[1] for s in selected], dtype=int)
    ids = [f"pair_{i}" for i in range(len(px_idx))]
    return MatchedFiducials(
        ids=ids, image_px=px_table.points[px_idx], gds_um=gds_table.points[gds_idx]
    )


def match_fiducials(
    fiducials_px: FiducialTable,
    fiducials_gds: FiducialTable,
    method: str = "auto",
    gate: float = 0.75,
) -> MatchedFiducials:
    """Match detected and nominal fiducials using ID/order/assignment methods."""
    if method not in {"auto", "id", "ordered", "hungarian", "nearest"}:
        raise ValueError(f"Unsupported matching method: {method}")

    if method in {"auto", "id"}:
        by_id = _match_by_id(fiducials_px, fiducials_gds)
        if by_id is not None:
            return by_id
        by_corner = _match_by_corner_labels(fiducials_px, fiducials_gds)
        if by_corner is not None:
            LOGGER.info("Using inferred corner-label matching (TL/BL/BR).")
            return by_corner
        if method == "id":
            raise ValueError("No shared IDs found between fiducials CSV files.")

    if method == "ordered":
        if fiducials_px.points.shape[0] != fiducials_gds.points.shape[0]:
            raise ValueError("Ordered matching requires equal-length fiducial lists.")
        return _match_by_order(fiducials_px, fiducials_gds)

    if method == "hungarian":
        return _match_by_hungarian(fiducials_px, fiducials_gds, gate=gate)

    if method == "nearest":
        return _match_by_nearest(fiducials_px, fiducials_gds, gate=gate)

    try:
        return _match_by_hungarian(fiducials_px, fiducials_gds, gate=gate)
    except ValueError:
        try:
            return _match_by_nearest(fiducials_px, fiducials_gds, gate=gate)
        except ValueError:
            if fiducials_px.points.shape[0] == fiducials_gds.points.shape[0]:
                return _match_by_order(fiducials_px, fiducials_gds)
            raise


def points_apply_transform(points_xy: np.ndarray, transform_px_to_um: np.ndarray) -> np.ndarray:
    """Apply homogeneous 3x3 transform to Nx2 point array."""
    points = np.asarray(points_xy, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points_xy must be an Nx2 array.")
    if transform_px_to_um.shape != (3, 3):
        raise ValueError("transform_px_to_um must be 3x3.")

    hom = np.column_stack([points, np.ones((points.shape[0], 1), dtype=np.float64)])
    transformed = (transform_px_to_um @ hom.T).T
    return transformed[:, :2]


def estimate_affine_ransac(
    image_points_px: np.ndarray,
    gds_points_um: np.ndarray,
    ids: list[str] | None = None,
    ransac_reproj_threshold_um: float = 0.6,
    confidence: float = 0.99,
    max_iters: int = 5000,
    model: str = "affine",
) -> RegistrationFit:
    """Estimate affine transform from image pixels to GDS microns using RANSAC."""
    src = np.asarray(image_points_px, dtype=np.float64)
    dst = np.asarray(gds_points_um, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or src.shape[0] < 3:
        raise ValueError(
            "image_points_px and gds_points_um must be Nx2 with N>=3 and matching shape."
        )

    if model not in {"affine", "similarity"}:
        raise ValueError("model must be 'affine' or 'similarity'")

    # With exactly 3 points and affine model, solve deterministically so all
    # correspondences are satisfied exactly (if non-degenerate).
    if src.shape[0] == 3 and model == "affine":
        affine_2x3 = cv2.getAffineTransform(src.astype(np.float32), dst.astype(np.float32)).astype(
            np.float64
        )
        inliers = np.ones((src.shape[0], 1), dtype=np.uint8)
    # With 3 points for similarity, avoid random sampling and use all points.
    elif src.shape[0] <= 3 and model == "similarity":
        affine_2x3, _ = cv2.estimateAffinePartial2D(
            src,
            dst,
            method=cv2.LMEDS,
            refineIters=50,
        )
        inliers = np.ones((src.shape[0], 1), dtype=np.uint8)
    elif src.shape[0] <= 3:
        affine_2x3, _ = cv2.estimateAffine2D(
            src,
            dst,
            method=cv2.LMEDS,
            refineIters=50,
        )
        inliers = np.ones((src.shape[0], 1), dtype=np.uint8)
    elif model == "similarity":
        affine_2x3, inliers = cv2.estimateAffinePartial2D(
            src,
            dst,
            method=cv2.RANSAC,
            ransacReprojThreshold=ransac_reproj_threshold_um,
            confidence=confidence,
            maxIters=max_iters,
            refineIters=50,
        )
    else:
        affine_2x3, inliers = cv2.estimateAffine2D(
            src,
            dst,
            method=cv2.RANSAC,
            ransacReprojThreshold=ransac_reproj_threshold_um,
            confidence=confidence,
            maxIters=max_iters,
            refineIters=50,
        )

    if affine_2x3 is None:
        raise ValueError("Affine estimation failed.")

    transform = np.eye(3, dtype=np.float64)
    transform[:2, :] = affine_2x3

    predicted = points_apply_transform(src, transform)
    residuals = predicted - dst
    rms = float(np.sqrt(np.mean(np.sum(residuals**2, axis=1))))

    inlier_mask = (
        np.ones(src.shape[0], dtype=bool) if inliers is None else inliers.reshape(-1).astype(bool)
    )
    inlier_res = residuals[inlier_mask]
    rms_inliers = (
        float(np.sqrt(np.mean(np.sum(inlier_res**2, axis=1))))
        if inlier_res.shape[0] > 0
        else float("nan")
    )

    out_ids = ids if ids is not None else [str(i) for i in range(src.shape[0])]

    summary = ResidualSummary(
        ids=out_ids,
        predicted_um=predicted,
        residuals_um=residuals,
        rms_um=rms,
        rms_inliers_um=rms_inliers,
    )
    return RegistrationFit(transform_px_to_um=transform, inlier_mask=inlier_mask, residuals=summary)


def estimate_registration_auto_model(
    image_points_px: np.ndarray,
    gds_points_um: np.ndarray,
    ids: list[str] | None = None,
    ransac_reproj_threshold_um: float = 0.6,
    confidence: float = 0.99,
    max_iters: int = 5000,
) -> tuple[RegistrationFit, str]:
    """Estimate registration and select model automatically."""
    src = np.asarray(image_points_px, dtype=np.float64)
    if src.shape[0] <= 3:
        # With only 3 fiducials, keep affine behavior deterministic and aligned
        # with established stable runs.
        fit = estimate_affine_ransac(
            image_points_px=image_points_px,
            gds_points_um=gds_points_um,
            ids=ids,
            ransac_reproj_threshold_um=ransac_reproj_threshold_um,
            confidence=confidence,
            max_iters=max_iters,
            model="affine",
        )
        return fit, "affine"

    fit_similarity = estimate_affine_ransac(
        image_points_px=image_points_px,
        gds_points_um=gds_points_um,
        ids=ids,
        ransac_reproj_threshold_um=ransac_reproj_threshold_um,
        confidence=confidence,
        max_iters=max_iters,
        model="similarity",
    )
    fit_affine = estimate_affine_ransac(
        image_points_px=image_points_px,
        gds_points_um=gds_points_um,
        ids=ids,
        ransac_reproj_threshold_um=ransac_reproj_threshold_um,
        confidence=confidence,
        max_iters=max_iters,
        model="affine",
    )
    if fit_affine.residuals.rms_um + 1e-9 < fit_similarity.residuals.rms_um:
        return fit_affine, "affine"
    return fit_similarity, "similarity"


def refine_transform_weighted(
    image_points_px: np.ndarray,
    gds_points_um: np.ndarray,
    initial_transform_px_to_um: np.ndarray,
    weights: np.ndarray | None = None,
    model: str = "affine",
    huber_scale_um: float = 0.6,
    ids: list[str] | None = None,
) -> RegistrationFit:
    """Refine transform with weighted robust least squares."""
    src = np.asarray(image_points_px, dtype=np.float64)
    dst = np.asarray(gds_points_um, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or src.shape[0] < 3:
        raise ValueError(
            "image_points_px and gds_points_um must be Nx2 with N>=3 and matching shape."
        )
    if initial_transform_px_to_um.shape != (3, 3):
        raise ValueError("initial_transform_px_to_um must be 3x3")
    if model not in {"affine", "similarity"}:
        raise ValueError("model must be 'affine' or 'similarity'")
    if huber_scale_um <= 0:
        raise ValueError("huber_scale_um must be positive")

    if weights is None:
        w = np.ones(src.shape[0], dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.shape[0] != src.shape[0]:
            raise ValueError("weights length must equal number of points")
        w = np.clip(w, 1e-4, None)
    w = w / max(np.mean(w), 1e-9)
    w_sqrt = np.sqrt(w)

    init = initial_transform_px_to_um[:2, :]
    if model == "similarity":
        p0 = np.array([init[0, 0], init[1, 0], init[0, 2], init[1, 2]], dtype=np.float64)
    else:
        p0 = init.reshape(-1).astype(np.float64)

    def _params_to_transform(p: np.ndarray) -> np.ndarray:
        t = np.eye(3, dtype=np.float64)
        if model == "similarity":
            a, b, tx, ty = [float(v) for v in p]
            t[0, 0] = a
            t[0, 1] = -b
            t[1, 0] = b
            t[1, 1] = a
            t[0, 2] = tx
            t[1, 2] = ty
        else:
            t[:2, :] = np.asarray(p, dtype=np.float64).reshape(2, 3)
        return t

    def _residual_vector(p: np.ndarray) -> np.ndarray:
        pred = points_apply_transform(src, _params_to_transform(p))
        res = pred - dst
        weighted = res * w_sqrt[:, None]
        return weighted.reshape(-1)

    sol = least_squares(
        _residual_vector,
        p0,
        method="trf",
        loss="huber",
        f_scale=float(huber_scale_um),
        max_nfev=2000,
    )
    transform = _params_to_transform(sol.x)
    predicted = points_apply_transform(src, transform)
    residuals = predicted - dst
    rms = float(np.sqrt(np.mean(np.sum(residuals**2, axis=1))))

    # Guard: if the unweighted RMS worsened (can happen because the optimizer
    # minimises the *weighted* objective), fall back to the initial transform.
    pred_init = points_apply_transform(src, initial_transform_px_to_um)
    rms_init = float(np.sqrt(np.mean(np.sum((pred_init - dst) ** 2, axis=1))))
    if rms > rms_init:
        transform = initial_transform_px_to_um.copy()
        predicted = pred_init
        residuals = pred_init - dst
        rms = rms_init

    out_ids = ids if ids is not None else [str(i) for i in range(src.shape[0])]
    # All points are used in refine_transform_weighted (no outlier rejection).
    summary = ResidualSummary(
        ids=out_ids,
        predicted_um=predicted,
        residuals_um=residuals,
        rms_um=rms,
        rms_inliers_um=rms,
    )
    inlier_mask = np.ones(src.shape[0], dtype=bool)
    return RegistrationFit(transform_px_to_um=transform, inlier_mask=inlier_mask, residuals=summary)


def split_inlier_outlier_indices(inlier_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return integer indices of inliers and outliers."""
    mask = np.asarray(inlier_mask).astype(bool).reshape(-1)
    inlier_idx = np.where(mask)[0]
    outlier_idx = np.where(~mask)[0]
    return inlier_idx, outlier_idx


def estimate_pixel_size_um(transform_px_to_um: np.ndarray) -> float:
    """Estimate scalar output pixel size from affine linear component."""
    linear = transform_px_to_um[:2, :2]
    col0 = float(np.linalg.norm(linear[:, 0]))
    col1 = float(np.linalg.norm(linear[:, 1]))
    return max(1e-6, 0.5 * (col0 + col1))


def registration_pixel_size_um(
    config_pixel_size_um: float,
    transform_px_to_um: np.ndarray,
) -> float:
    """Return a pose-scoring pitch no finer than the microscope sampling."""
    if config_pixel_size_um <= 0:
        raise ValueError("config_pixel_size_um must be positive")
    return max(float(config_pixel_size_um), estimate_pixel_size_um(transform_px_to_um))


def _resize_ecc_image(image: np.ndarray, scale: float) -> tuple[np.ndarray, float, float]:
    """Resize an ECC image and return the actual x/y scale factors."""
    if scale >= 0.999:
        return image, 1.0, 1.0
    height, width = image.shape[:2]
    new_w = max(8, int(round(width * scale)))
    new_h = max(8, int(round(height * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, float(new_w) / float(width), float(new_h) / float(height)


def _scale_ecc_warp(warp: np.ndarray, scale_x: float, scale_y: float) -> np.ndarray:
    """Scale ECC translation when the image pyramid level changes."""
    scaled = np.asarray(warp, dtype=np.float32).copy()
    scaled[0, 2] *= float(scale_x)
    scaled[1, 2] *= float(scale_y)
    return scaled


def find_transform_ecc_pyramid(
    template: np.ndarray,
    moving: np.ndarray,
    *,
    number_of_iterations: int = 80,
    termination_eps: float = 1e-5,
    max_side_px: int = 1024,
    gauss_filt_size: int = 5,
) -> tuple[float, np.ndarray]:
    """Estimate an affine ECC warp coarse-to-fine, capped near ``max_side_px``."""
    if template.shape != moving.shape:
        raise ValueError("ECC template and moving images must have the same shape")
    longest = max(template.shape[:2])
    finest = 1.0 if longest <= max_side_px else float(max_side_px) / float(longest)
    scales: list[float] = []
    scale = finest
    while True:
        scales.append(scale)
        if scale <= finest / 8.0 or max(template.shape[:2]) * scale <= 64:
            break
        scale *= 0.5
    scales = sorted(scales)

    warp = np.eye(2, 3, dtype=np.float32)
    cc = float("nan")
    prev_sx = 1.0
    prev_sy = 1.0
    for index, level in enumerate(scales):
        template_lvl, sx, sy = _resize_ecc_image(template, level)
        moving_lvl, _, _ = _resize_ecc_image(moving, level)
        if index > 0:
            warp = _scale_ecc_warp(warp, sx / prev_sx, sy / prev_sy)
        level_iters = number_of_iterations if index == len(scales) - 1 else max(20, number_of_iterations // 2)
        level_criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            int(level_iters),
            float(termination_eps),
        )
        cc, warp = cv2.findTransformECC(
            templateImage=template_lvl.astype(np.float32),
            inputImage=moving_lvl.astype(np.float32),
            warpMatrix=warp,
            motionType=cv2.MOTION_AFFINE,
            criteria=level_criteria,
            inputMask=None,
            gaussFiltSize=int(gauss_filt_size),
        )
        prev_sx, prev_sy = sx, sy

    # Map the finest-level warp back to the original raster.
    if prev_sx < 0.999 or prev_sy < 0.999:
        warp = _scale_ecc_warp(warp, 1.0 / prev_sx, 1.0 / prev_sy)
    return float(cc), np.asarray(warp, dtype=np.float32)


def compute_bbox_from_gds_points(
    points_um: np.ndarray, margin_um: float = 0.0
) -> tuple[float, float, float, float]:
    """Compute XY bounds from nominal GDS fiducial positions."""
    points = np.asarray(points_um, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] == 0:
        raise ValueError("points_um must be a non-empty Nx2 array")
    min_xy = points.min(axis=0)
    max_xy = points.max(axis=0)
    return (
        float(min_xy[0] - margin_um),
        float(min_xy[1] - margin_um),
        float(max_xy[0] + margin_um),
        float(max_xy[1] + margin_um),
    )


def validate_alignment(
    matched: MatchedFiducials,
    fit: RegistrationFit,
    image_px_override: np.ndarray | None = None,
) -> dict[str, float | list[dict[str, float | str]]]:
    """Compute and return per-fiducial residuals for alignment validation.

    For a 3-point exact affine fit the residuals should be < 1e-3 µm.  Large
    residuals (> 0.1 µm) indicate a centroid convention mismatch between the
    image-side and GDS-side fiducial extraction and should be investigated
    before running any metrology steps.

    Parameters
    ----------
    matched:
        Matched fiducial correspondences.
    fit:
        Estimated registration fit (residuals must already be populated).
    image_px_override:
        Optional Nx2 array of image pixel coordinates to use instead of
        ``matched.image_px`` (e.g. when local refinement was applied after
        matching).

    Returns a dict with:
      ``rms_um``          – overall RMS over all points (µm)
      ``rms_inliers_um``  – RMS over inlier points only (µm, preferred metric)
      ``per_fiducial``    – list of per-fiducial dicts with keys
                            id, image_x_px, image_y_px, gds_x_um, gds_y_um,
                            predicted_x_um, predicted_y_um,
                            residual_x_um, residual_y_um, residual_norm_um, inlier
    """
    img_px = np.asarray(
        image_px_override if image_px_override is not None else matched.image_px, dtype=np.float64
    )
    per: list[dict[str, float | str]] = []
    for i, fid in enumerate(fit.residuals.ids):
        rx = float(fit.residuals.residuals_um[i, 0])
        ry = float(fit.residuals.residuals_um[i, 1])
        norm = float(np.hypot(rx, ry))
        per.append(
            {
                "id": str(fid),
                "image_x_px": float(img_px[i, 0]) if i < img_px.shape[0] else float("nan"),
                "image_y_px": float(img_px[i, 1]) if i < img_px.shape[0] else float("nan"),
                "gds_x_um": float(matched.gds_um[i, 0]),
                "gds_y_um": float(matched.gds_um[i, 1]),
                "predicted_x_um": float(fit.residuals.predicted_um[i, 0]),
                "predicted_y_um": float(fit.residuals.predicted_um[i, 1]),
                "residual_x_um": rx,
                "residual_y_um": ry,
                "residual_norm_um": norm,
                "inlier": int(fit.inlier_mask[i]),
            }
        )
        LOGGER.debug(
            "Fiducial %-4s  img=(%9.3f, %9.3f)px  gds=(%8.4f, %8.4f)µm  "
            "pred=(%8.4f, %8.4f)µm  residual=(%+7.4f, %+7.4f)µm  norm=%6.4f µm%s",
            fid,
            img_px[i, 0] if i < img_px.shape[0] else float("nan"),
            img_px[i, 1] if i < img_px.shape[0] else float("nan"),
            matched.gds_um[i, 0],
            matched.gds_um[i, 1],
            fit.residuals.predicted_um[i, 0],
            fit.residuals.predicted_um[i, 1],
            rx,
            ry,
            norm,
            "  [OUTLIER]" if not fit.inlier_mask[i] else "",
        )

    return {
        "rms_um": float(fit.residuals.rms_um),
        "rms_inliers_um": float(fit.residuals.rms_inliers_um),
        "per_fiducial": per,
    }


def warp_image_to_gds(
    image: np.ndarray,
    transform_px_to_um: np.ndarray,
    bbox_um: tuple[float, float, float, float],
    pixel_size_um: float,
) -> WarpResult:
    """Warp image into a GDS-aligned raster frame."""
    if transform_px_to_um.shape != (3, 3):
        raise ValueError("transform_px_to_um must be 3x3")
    if pixel_size_um <= 0:
        raise ValueError("pixel_size_um must be positive")

    xmin, ymin, xmax, ymax = bbox_um
    if xmax <= xmin or ymax <= ymin:
        raise ValueError("Invalid bbox_um values")

    width = max(1, int(np.ceil((xmax - xmin) / pixel_size_um)))
    height = max(1, int(np.ceil((ymax - ymin) / pixel_size_um)))

    gds_pixel_to_um = np.array(
        [
            [pixel_size_um, 0.0, xmin + 0.5 * pixel_size_um],
            [0.0, -pixel_size_um, ymax - 0.5 * pixel_size_um],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    um_to_px = np.linalg.inv(transform_px_to_um)
    dst_to_src = um_to_px @ gds_pixel_to_um
    matrix_2x3 = dst_to_src[:2, :]

    warped = cv2.warpAffine(
        image,
        matrix_2x3,
        dsize=(width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return WarpResult(warped_image=warped, bbox_um=bbox_um, pixel_size_um=pixel_size_um)


def refine_affine_with_ecc(
    image: np.ndarray,
    transform_px_to_um: np.ndarray,
    design_mask_gds_frame: np.ndarray,
    bbox_um: tuple[float, float, float, float],
    pixel_size_um: float,
    number_of_iterations: int = 100,
    termination_eps: float = 1e-5,
) -> tuple[np.ndarray, float]:
    """Refine initial affine by ECC in the warped GDS frame."""
    if transform_px_to_um.shape != (3, 3):
        raise ValueError("transform_px_to_um must be 3x3")
    if design_mask_gds_frame.ndim != 2:
        raise ValueError("design_mask_gds_frame must be 2D")

    warped = warp_image_to_gds(
        image=image,
        transform_px_to_um=transform_px_to_um,
        bbox_um=bbox_um,
        pixel_size_um=pixel_size_um,
    ).warped_image

    warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped

    moving = warped_gray.astype(np.float32)
    template = (design_mask_gds_frame > 0).astype(np.float32) * 255.0
    moving = cv2.normalize(moving, None, 0, 255, cv2.NORM_MINMAX)

    try:
        cc, warp_ecc = find_transform_ecc_pyramid(
            template,
            moving,
            number_of_iterations=int(number_of_iterations),
            termination_eps=float(termination_eps),
        )
    except cv2.error as exc:
        LOGGER.warning("ECC refinement failed; returning original transform. %s", exc)
        return transform_px_to_um.copy(), float("nan")

    ecc_h = np.eye(3, dtype=np.float64)
    ecc_h[:2, :] = warp_ecc.astype(np.float64)

    xmin, _, _, ymax = bbox_um
    gds_pixel_to_um = np.array(
        [
            [pixel_size_um, 0.0, xmin + 0.5 * pixel_size_um],
            [0.0, -pixel_size_um, ymax - 0.5 * pixel_size_um],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    um_to_gds_pixel = np.linalg.inv(gds_pixel_to_um)

    def _compose(ecc_matrix: np.ndarray) -> np.ndarray:
        return gds_pixel_to_um @ ecc_matrix @ um_to_gds_pixel @ transform_px_to_um

    candidate_a = _compose(ecc_h)
    candidate_b = _compose(np.linalg.inv(ecc_h))

    def _mismatch(transform: np.ndarray) -> float:
        warped_c = warp_image_to_gds(
            image=image,
            transform_px_to_um=transform,
            bbox_um=bbox_um,
            pixel_size_um=pixel_size_um,
        ).warped_image
        if warped_c.ndim == 3:
            warped_c = cv2.cvtColor(warped_c, cv2.COLOR_BGR2GRAY)
        return float(np.mean(np.abs(warped_c.astype(np.float32) - template.astype(np.float32))))

    err_a = _mismatch(candidate_a)
    err_b = _mismatch(candidate_b)
    refined = candidate_a if err_a <= err_b else candidate_b
    return refined, float(cc)
