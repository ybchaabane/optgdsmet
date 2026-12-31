"""Independent registration and reconstruction checks against synthetic truth."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from optgdsmet.config import load_config
from optgdsmet.gds.layout import read_gds_polygons
from optgdsmet.gds.rasterize import compute_bbox_from_polygons, rasterize_polygons
from optgdsmet.geometry.frame import GdsFrame
from optgdsmet.registration.alignment import (
    estimate_affine_ransac,
    points_apply_transform,
    warp_image_to_gds,
)
from optgdsmet.registration.contour import register_fiducial_free
from optgdsmet.registration.quality import measure_overlay_quality
from optgdsmet.vision.fiducials import detect_fiducials
from optgdsmet.vision.microscope import load_microscope_image

_DEVICE_SPLIT_X_UM = 65.0


def _as_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError("image must be grayscale or BGR/BGRA")


def _finite(value: float) -> float | None:
    number = float(value)
    return number if np.isfinite(number) else None


def mask_iou(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Return intersection-over-union for two binary masks on the same grid."""
    ref = np.asarray(reference) > 0
    cand = np.asarray(candidate) > 0
    if ref.shape != cand.shape:
        raise ValueError("masks must share a shape")
    union = np.logical_or(ref, cand)
    if not np.any(union):
        return float("nan")
    return float(np.logical_and(ref, cand).sum() / union.sum())


def sample_image_grid(image_shape: tuple[int, ...], step_px: int = 24) -> np.ndarray:
    """Return a regular pixel grid covering the image interior."""
    height, width = int(image_shape[0]), int(image_shape[1])
    xs = np.arange(0.5 * step_px, max(width - 0.5 * step_px, 0.5 * step_px), step_px)
    ys = np.arange(0.5 * step_px, max(height - 0.5 * step_px, 0.5 * step_px), step_px)
    grid_x, grid_y = np.meshgrid(xs, ys)
    return np.column_stack([grid_x.ravel(), grid_y.ravel()]).astype(np.float64)


def pose_error_um(
    image_shape: tuple[int, ...],
    estimated_px_to_um: np.ndarray,
    truth_px_to_um: np.ndarray,
    step_px: int = 24,
) -> dict[str, float | None]:
    """Compare estimated and truth transforms on a held-out image grid."""
    grid = sample_image_grid(image_shape, step_px=step_px)
    estimated = points_apply_transform(grid, np.asarray(estimated_px_to_um, dtype=np.float64))
    truth = points_apply_transform(grid, np.asarray(truth_px_to_um, dtype=np.float64))
    delta = np.linalg.norm(estimated - truth, axis=1)
    return {
        "pose_rms_um": _finite(float(np.sqrt(np.mean(delta * delta)))),
        "pose_median_um": _finite(float(np.median(delta))),
        "pose_p95_um": _finite(float(np.percentile(delta, 95))),
        "pose_max_um": _finite(float(np.max(delta))),
        "pose_sample_count": int(delta.size),
    }


def resample_mask_to_frame(
    mask: np.ndarray,
    source_pixel_to_um: np.ndarray,
    frame: GdsFrame,
) -> np.ndarray:
    """Resample a source raster onto the analysis GDS frame."""
    height = max(1, int(np.ceil((frame.ymax - frame.ymin) / frame.pixel_size_um)))
    width = max(1, int(np.ceil((frame.xmax - frame.xmin) / frame.pixel_size_um)))
    cols, rows = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    um = frame.px_to_um(np.column_stack([cols.ravel(), rows.ravel()]))
    source_px = points_apply_transform(
        um, np.linalg.inv(np.asarray(source_pixel_to_um, dtype=np.float64))
    )
    map_x = source_px[:, 0].reshape(height, width).astype(np.float32)
    map_y = source_px[:, 1].reshape(height, width).astype(np.float32)
    sampled = cv2.remap(
        (np.asarray(mask) > 0).astype(np.uint8),
        map_x,
        map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return (sampled > 0).astype(np.uint8)


def _edge_magnitude(image: np.ndarray) -> np.ndarray:
    gray = image.astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _square_edge_template(size_px: int, pad_px: int = 6) -> np.ndarray:
    side = max(7, int(size_px))
    template = np.zeros((side + 2 * pad_px, side + 2 * pad_px), dtype=np.float32)
    template[pad_px : pad_px + side, pad_px : pad_px + side] = 1.0
    return _edge_magnitude(template)


def locate_landmarks(
    warped_image: np.ndarray,
    frame: GdsFrame,
    landmarks_um: dict[str, list[float] | tuple[float, float]],
    landmark_size_um: float,
    min_score: float = 0.30,
) -> dict[str, Any]:
    """Find unused square landmarks in the warped GDS frame by template match."""
    gray = _as_gray(warped_image)
    size_px = max(7, int(round(float(landmark_size_um) / frame.pixel_size_um)))
    template = _square_edge_template(size_px)
    search_px = max(template.shape[0], int(round(2.2 * float(landmark_size_um) / frame.pixel_size_um)))
    found: dict[str, list[float]] = {}
    errors: list[float] = []
    missing: list[str] = []

    for name, xy in landmarks_um.items():
        expected = np.asarray([[float(xy[0]), float(xy[1])]], dtype=np.float64)
        col, row = frame.um_to_px(expected)[0]
        x0 = max(0, int(np.floor(col - search_px)))
        y0 = max(0, int(np.floor(row - search_px)))
        x1 = min(gray.shape[1], int(np.ceil(col + search_px)))
        y1 = min(gray.shape[0], int(np.ceil(row + search_px)))
        crop = gray[y0:y1, x0:x1]
        if crop.shape[0] < template.shape[0] or crop.shape[1] < template.shape[1]:
            missing.append(name)
            continue
        match = cv2.matchTemplate(_edge_magnitude(crop), template, cv2.TM_CCOEFF_NORMED)
        _, score, _, max_loc = cv2.minMaxLoc(match)
        if float(score) < float(min_score):
            missing.append(name)
            continue
        detected_px = np.array(
            [
                [
                    max_loc[0] + 0.5 * template.shape[1] + x0,
                    max_loc[1] + 0.5 * template.shape[0] + y0,
                ]
            ],
            dtype=np.float64,
        )
        detected_um = frame.px_to_um(detected_px)[0]
        found[name] = [float(detected_um[0]), float(detected_um[1])]
        errors.append(float(np.linalg.norm(detected_um - expected[0])))

    rms = float(np.sqrt(np.mean(np.square(errors)))) if errors else float("nan")
    return {
        "landmark_count_expected": len(landmarks_um),
        "landmark_count_found": len(found),
        "landmark_missing": missing,
        "landmark_rms_um": _finite(rms),
        "landmark_max_um": _finite(float(np.max(errors)) if errors else float("nan")),
        "landmarks_detected_um": found,
    }


def device_roi_mask(
    frame: GdsFrame,
    shape: tuple[int, int],
    bbox_um: list[float] | tuple[float, ...],
) -> np.ndarray:
    """Return a boolean mask for the synthetic device interior."""
    xmin, ymin, xmax, ymax = (float(v) for v in bbox_um)
    cols, rows = np.meshgrid(np.arange(shape[1], dtype=np.float64), np.arange(shape[0], dtype=np.float64))
    um = frame.px_to_um(np.column_stack([cols.ravel(), rows.ravel()]))
    inside = (
        (um[:, 0] >= xmin)
        & (um[:, 0] <= xmax)
        & (um[:, 1] >= ymin)
        & (um[:, 1] <= ymax)
    )
    return inside.reshape(shape)


def _half_exclusion(shape: tuple[int, int], frame: GdsFrame, keep_left: bool) -> np.ndarray:
    cols = np.arange(shape[1], dtype=np.float64)
    rows = np.zeros_like(cols)
    xs = frame.px_to_um(np.column_stack([cols, rows]))[:, 0]
    exclude = np.zeros(shape, dtype=np.uint8)
    if keep_left:
        exclude[:, xs >= _DEVICE_SPLIT_X_UM] = 1
    else:
        exclude[:, xs < _DEVICE_SPLIT_X_UM] = 1
    return exclude


def heldout_overlay_scores(
    warped_image: np.ndarray,
    design_mask: np.ndarray,
    frame: GdsFrame,
) -> dict[str, float | None]:
    """Score overlay residual on left and right halves of the layout."""
    left = measure_overlay_quality(
        warped_image,
        design_mask,
        frame.pixel_size_um,
        exclusion_mask=_half_exclusion(design_mask.shape, frame, keep_left=True),
    )
    right = measure_overlay_quality(
        warped_image,
        design_mask,
        frame.pixel_size_um,
        exclusion_mask=_half_exclusion(design_mask.shape, frame, keep_left=False),
    )
    return {
        "heldout_left_median_um": _finite(left.median_edge_residual_um),
        "heldout_right_median_um": _finite(right.median_edge_residual_um),
        "heldout_left_p95_um": _finite(left.p95_edge_residual_um),
        "heldout_right_p95_um": _finite(right.p95_edge_residual_um),
    }


def _read_metric_map(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {}
    if {"metric_name", "value"}.issubset(rows[0]):
        return {str(row["metric_name"]): str(row["value"]) for row in rows}
    if {"metric", "value"}.issubset(rows[0]):
        return {str(row["metric"]): str(row["value"]) for row in rows}
    return {}


def _optional_float(raw: str | None) -> float | None:
    if raw is None or raw == "":
        return None
    try:
        return _finite(float(raw))
    except ValueError:
        return None


def read_pipeline_metrics(analysis_dir: Path) -> dict[str, float | None]:
    """Read existing pipeline metrology scores from one analysis run."""
    summary = _read_metric_map(Path(analysis_dir) / "metrics_summary.csv")
    edges = _read_metric_map(Path(analysis_dir) / "metrology" / "edge_distance_stats.csv")
    return {
        "device_iou": _optional_float(summary.get("iou")),
        "edge_bias_median_um": _optional_float(
            summary.get("edge_distance_signed_median_um") or edges.get("signed_median")
        ),
        "cd_bias_median_um": _optional_float(summary.get("cd_bias_median_um")),
        "cd_feature_count": _optional_float(summary.get("cd_feature_count")),
    }


def _label_image_corners(points_px: np.ndarray) -> dict[str, np.ndarray]:
    pts = np.asarray(points_px, dtype=np.float64)
    if pts.shape[0] < 3:
        raise ValueError("three fiducial detections are required")
    order_x = np.argsort(pts[:, 0])
    left = pts[order_x[:2]]
    right = pts[order_x[-1]]
    top_left = left[np.argmin(left[:, 1])]
    bottom_left = left[np.argmax(left[:, 1])]
    return {"TL": top_left, "BL": bottom_left, "BR": right}


def fiducial_affine_init(
    image: np.ndarray,
    config_path: Path,
    fiducials_um: dict[str, list[float] | tuple[float, float]],
) -> np.ndarray | None:
    """Estimate a fiducial-only affine transform, without contour refinement."""
    if len(fiducials_um) < 3:
        return None
    cfg = load_config(config_path)
    detections = detect_fiducials(image, cfg.fiducial_spec)
    if len(detections) < 3:
        return None
    detected = np.asarray([[det.x_px, det.y_px] for det in detections[:3]], dtype=np.float64)
    labeled = _label_image_corners(detected)
    image_pts = []
    gds_pts = []
    for name in ("TL", "BL", "BR"):
        if name not in fiducials_um:
            return None
        image_pts.append(labeled[name])
        gds_pts.append(np.asarray(fiducials_um[name], dtype=np.float64))
    fit = estimate_affine_ransac(
        np.asarray(image_pts, dtype=np.float64),
        np.asarray(gds_pts, dtype=np.float64),
        ids=["TL", "BL", "BR"],
        model="affine",
    )
    return fit.transform_px_to_um


def split_contour_scores(
    image: np.ndarray,
    polygons: list[np.ndarray],
    bbox_um: tuple[float, float, float, float],
    pixel_size_um: float,
    initial_transform_px_to_um: np.ndarray | None,
) -> dict[str, float | None | str]:
    """Fit contours on the left half and score overlay on the unused right half."""
    left_polygons = [
        poly for poly in polygons if float(np.mean(np.asarray(poly)[:, 0])) < _DEVICE_SPLIT_X_UM
    ]
    if len(left_polygons) < 2:
        return {
            "split_fit_status": "too_few_left_polygons",
            "split_fit_right_median_um": None,
            "split_fit_right_p95_um": None,
        }
    try:
        fit = register_fiducial_free(
            image=image,
            polygons=left_polygons,
            bbox_um=bbox_um,
            pixel_size_um=pixel_size_um,
            initial_transform_px_to_um=initial_transform_px_to_um,
        )
    except Exception as exc:  # noqa: BLE001 - validation records the failure
        return {
            "split_fit_status": f"failed:{type(exc).__name__}",
            "split_fit_right_median_um": None,
            "split_fit_right_p95_um": None,
        }

    design = rasterize_polygons(polygons, pixel_size_um=pixel_size_um, bbox_um=bbox_um)
    warped = warp_image_to_gds(image, fit.transform_px_to_um, bbox_um, pixel_size_um)
    frame = GdsFrame(bbox_um=bbox_um, pixel_size_um=pixel_size_um)
    quality = measure_overlay_quality(
        warped.warped_image,
        design.mask,
        pixel_size_um,
        exclusion_mask=_half_exclusion(design.mask.shape, frame, keep_left=False),
    )
    return {
        "split_fit_status": "ok",
        "split_fit_right_median_um": _finite(quality.median_edge_residual_um),
        "split_fit_right_p95_um": _finite(quality.p95_edge_residual_um),
    }


def score_analysis_run(
    demo_dir: Path,
    analysis_dir: Path,
    modality: str,
) -> dict[str, Any]:
    """Score one pipeline run against synthetic truth artifacts."""
    demo_dir = Path(demo_dir)
    analysis_dir = Path(analysis_dir)
    truth = json.loads((demo_dir / "truth.json").read_text(encoding="utf-8"))
    transform_path = analysis_dir / "registration" / "transform.json"
    transform_full_path = analysis_dir / "registration" / "transform_full.json"
    if not transform_path.exists():
        return {"status": "missing_transform"}

    transform = json.loads(transform_path.read_text(encoding="utf-8"))
    image_path = demo_dir / ("img_sem.png" if modality == "sem" else "img_phase.png")
    image = load_microscope_image(image_path)
    truth_key = "sem_px_to_gds" if modality == "sem" else "phase_px_to_gds"
    estimated = np.asarray(transform["transform_px_to_um"], dtype=np.float64)
    truth_tf = np.asarray(truth[truth_key], dtype=np.float64)
    model = str(transform.get("registration_model", ""))
    frame = GdsFrame.from_transform_json(transform_path)
    warped = cv2.imread(
        str(analysis_dir / "registration" / "warped_to_gds.png"), cv2.IMREAD_UNCHANGED
    )
    if warped is None:
        return {"status": "missing_warp"}

    polygons = read_gds_polygons(demo_dir / "design.gds")
    bbox = compute_bbox_from_polygons(polygons, margin_um=0.0)
    design = rasterize_polygons(polygons, pixel_size_um=frame.pixel_size_um, bbox_um=frame.bbox_um)
    scores: dict[str, Any] = {
        "status": "ok",
        "registration_model": model,
        "overlay_independent": "contour" not in model,
        "overlay_median_um": _finite(
            float(transform.get("overlay_median_edge_residual_um", float("nan")))
        ),
        "overlay_p95_um": _finite(float(transform.get("overlay_p95_edge_residual_um", float("nan")))),
        "fiducial_rms_um": _finite(float(transform.get("rms_um", float("nan")))),
        "analysis_pixel_size_um": float(frame.pixel_size_um),
    }
    scores.update(pose_error_um(image.shape, estimated, truth_tf))
    scores.update(heldout_overlay_scores(warped, design.mask, frame))
    scores.update(read_pipeline_metrics(analysis_dir))

    landmarks = truth.get("landmarks_um") or {}
    if landmarks and transform_full_path.exists():
        full_frame = GdsFrame.from_transform_json(transform_full_path)
        warped_full = cv2.imread(
            str(analysis_dir / "registration" / "warped_to_gds_full.png"),
            cv2.IMREAD_UNCHANGED,
        )
        if warped_full is not None:
            landmark_size = float(truth.get("landmark_size_um", 3.0))
            scores.update(locate_landmarks(warped_full, full_frame, landmarks, landmark_size))
            truth_warp = warp_image_to_gds(
                image, truth_tf, full_frame.bbox_um, full_frame.pixel_size_um
            ).warped_image
            floor = locate_landmarks(truth_warp, full_frame, landmarks, landmark_size)
            scores["landmark_detector_floor_um"] = floor.get("landmark_rms_um")
            scores["landmark_detector_found"] = floor.get("landmark_count_found")

    split_init = None
    if truth.get("has_fiducials"):
        split_init = fiducial_affine_init(
            image,
            demo_dir / "config.yaml",
            truth.get("fiducials_um") or {},
        )
    scores["split_fit_init"] = "fiducial" if split_init is not None else "coarse"
    scores.update(
        split_contour_scores(
            image=image,
            polygons=polygons,
            bbox_um=bbox,
            pixel_size_um=frame.pixel_size_um,
            initial_transform_px_to_um=split_init,
        )
    )

    printed_path = analysis_dir / "metrology" / "printed_mask.png"
    process_name = truth.get("process_mask")
    design_name = truth.get("design_mask")
    source_affine = truth.get("design_pixel_to_gds")
    if printed_path.exists() and process_name and design_name and source_affine:
        printed = cv2.imread(str(printed_path), cv2.IMREAD_GRAYSCALE)
        process = cv2.imread(str(demo_dir / process_name), cv2.IMREAD_GRAYSCALE)
        design_truth = cv2.imread(str(demo_dir / design_name), cv2.IMREAD_GRAYSCALE)
        if printed is not None and process is not None and design_truth is not None:
            process_frame = resample_mask_to_frame(process, np.asarray(source_affine), frame)
            design_frame = resample_mask_to_frame(design_truth, np.asarray(source_affine), frame)
            if process_frame.shape != printed.shape:
                process_frame = cv2.resize(
                    process_frame,
                    (printed.shape[1], printed.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                design_frame = cv2.resize(
                    design_frame,
                    (printed.shape[1], printed.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            device_bbox = truth.get("device_bbox_um")
            if device_bbox:
                roi = device_roi_mask(frame, printed.shape, device_bbox)
                process_frame = np.where(roi, process_frame, 0)
                design_frame = np.where(roi, design_frame, 0)
                printed_roi = np.where(roi, printed, 0)
            else:
                printed_roi = printed
            scores["process_iou"] = _finite(mask_iou(process_frame, printed_roi))
            scores["design_iou_resampled"] = _finite(mask_iou(design_frame, printed_roi))
            scores["process_vs_design_iou"] = _finite(mask_iou(design_frame, process_frame))
    return scores
