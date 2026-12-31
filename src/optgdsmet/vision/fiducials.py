"""Cross-in-box fiducial detection utilities."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from optgdsmet.config import FiducialSpec


@dataclass(frozen=True)
class FiducialDetection:
    """Detected fiducial center, confidence, and bounding box."""

    x_px: float
    y_px: float
    score: float
    bbox_px: tuple[int, int, int, int]


@dataclass(frozen=True)
class FiducialGeometry:
    """Derived fiducial geometry useful for confidence-weighted registration."""

    id: str
    cross_x_px: float
    cross_y_px: float
    box_x_px: float
    box_y_px: float
    offset_x_px: float
    offset_y_px: float
    box_w_px: int
    box_h_px: int
    score: float
    local_contrast: float


@dataclass(frozen=True)
class _Candidate:
    x_px: float
    y_px: float
    score: float
    bbox_px: tuple[int, int, int, int]


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError("image must be a 2D grayscale or 3/4-channel array")


def _to_uint8_gray(image: np.ndarray) -> np.ndarray:
    gray = _to_grayscale(image)
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def _quadratic_subpixel_peak(profile: np.ndarray, index: int) -> float:
    if index <= 0 or index >= profile.size - 1:
        return float(index)
    y0, y1, y2 = float(profile[index - 1]), float(profile[index]), float(profile[index + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-9:
        return float(index)
    delta = 0.5 * (y0 - y2) / denom
    return float(index) + float(np.clip(delta, -1.0, 1.0))


def _estimate_cross_center_subpixel(roi_gray: np.ndarray) -> tuple[float, float, float]:
    roi_f = roi_gray.astype(np.float32)
    inv_full = 255.0 - roi_f
    h, w = inv_full.shape

    # Use only the central window to avoid bias from asymmetric box corners/serifs.
    win = int(round(0.52 * min(h, w)))
    win = max(9, min(win, min(h, w)))
    x0 = (w - win) // 2
    y0 = (h - win) // 2
    inv = inv_full[y0 : y0 + win, x0 : x0 + win]

    col_profile = inv.sum(axis=0)
    row_profile = inv.sum(axis=1)

    x_idx = int(np.argmax(col_profile))
    y_idx = int(np.argmax(row_profile))
    x_sub = _quadratic_subpixel_peak(col_profile, x_idx)
    y_sub = _quadratic_subpixel_peak(row_profile, y_idx)

    col_peak = float(col_profile[x_idx])
    row_peak = float(row_profile[y_idx])
    col_mean = float(col_profile.mean()) + 1e-6
    row_mean = float(row_profile.mean()) + 1e-6
    response = 0.5 * ((col_peak / col_mean) + (row_peak / row_mean))
    score = float(np.clip((response - 1.0) / 2.5, 0.0, 1.0))
    return x_sub + x0, y_sub + y0, score


def _build_cross_box_template(size_px: int) -> np.ndarray:
    size = max(15, size_px)
    template = np.full((size, size), 220, dtype=np.uint8)
    stroke = max(2, int(round(0.06 * size)))
    arm = int(round(0.33 * size))
    c = size // 2
    cv2.rectangle(template, (1, 1), (size - 2, size - 2), color=20, thickness=stroke)
    cv2.line(template, (c - arm, c), (c + arm, c), color=20, thickness=stroke)
    cv2.line(template, (c, c - arm), (c, c + arm), color=20, thickness=stroke)
    return template


def _local_maxima_points(
    score_map: np.ndarray, threshold: float, min_distance: int
) -> list[tuple[int, int]]:
    kernel = np.ones((2 * min_distance + 1, 2 * min_distance + 1), dtype=np.uint8)
    dilated = cv2.dilate(score_map, kernel)
    maxima_mask = (score_map >= dilated) & (score_map >= threshold)
    ys, xs = np.where(maxima_mask)
    values = score_map[ys, xs]
    order = np.argsort(values)[::-1]

    selected: list[tuple[int, int]] = []
    for idx in order:
        x = int(xs[idx])
        y = int(ys[idx])
        if all((x - sx) ** 2 + (y - sy) ** 2 >= (min_distance**2) for sx, sy in selected):
            selected.append((x, y))
    return selected


def _quadratic_2d_subpixel(score_map: np.ndarray, x: int, y: int) -> tuple[float, float]:
    x_sub = _quadratic_subpixel_peak(score_map[y, :], x)
    y_sub = _quadratic_subpixel_peak(score_map[:, x], y)
    return x_sub, y_sub


def _extract_template_candidates(
    image_gray: np.ndarray,
    expected_size_px: float,
    min_score: float,
    min_contrast: float,
) -> list[_Candidate]:
    pre = image_gray
    local_contrast = float(np.std(pre)) / 255.0
    if local_contrast < min_contrast:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        pre = clahe.apply(pre)
    pre = cv2.GaussianBlur(pre, (5, 5), 0)

    scale_factors = (0.7, 0.9, 1.1, 1.4, 1.8, 2.2)
    raw: list[_Candidate] = []
    match_images = (pre, 255 - pre)
    for scale in scale_factors:
        template_size = max(15, int(round(expected_size_px * scale)))
        template = _build_cross_box_template(template_size)
        for match_img in match_images:
            score_map = cv2.matchTemplate(match_img, template, cv2.TM_CCOEFF_NORMED)
            if score_map.size == 0:
                continue

            dynamic_threshold = max(min_score, min(0.90, float(np.max(score_map)) * 0.74))
            peak_points = _local_maxima_points(
                score_map,
                threshold=dynamic_threshold,
                min_distance=max(6, template_size // 2),
            )

            for px, py in peak_points:
                px_sub, py_sub = _quadratic_2d_subpixel(score_map, px, py)
                x = int(round(px_sub))
                y = int(round(py_sub))
                x0 = max(0, x)
                y0 = max(0, y)
                x1 = min(pre.shape[1], x0 + template_size)
                y1 = min(pre.shape[0], y0 + template_size)
                if (x1 - x0) < 6 or (y1 - y0) < 6:
                    continue

                roi = pre[y0:y1, x0:x1]
                cx_local, cy_local, cross_score = _estimate_cross_center_subpixel(roi)
                cx_cross = x0 + cx_local
                cy_cross = y0 + cy_local
                cx_box = x0 + 0.5 * ((x1 - x0) - 1.0)
                cy_box = y0 + 0.5 * ((y1 - y0) - 1.0)
                # Blend with bbox center to reduce directional bias from asymmetric cross arms.
                cx = 0.55 * cx_cross + 0.45 * cx_box
                cy = 0.55 * cy_cross + 0.45 * cy_box
                corr_score = float(score_map[py, px])
                score = float(np.clip(0.65 * corr_score + 0.35 * cross_score, 0.0, 1.0))
                if score < min_score:
                    continue

                raw.append(
                    _Candidate(
                        x_px=float(cx),
                        y_px=float(cy),
                        score=score,
                        bbox_px=(int(x0), int(y0), int(x1 - x0), int(y1 - y0)),
                    )
                )
    return raw


def _dedupe_candidates(candidates: list[_Candidate], expected_size_px: float) -> list[_Candidate]:
    ordered = sorted(candidates, key=lambda d: d.score, reverse=True)
    unique: list[_Candidate] = []
    min_dist = max(8.0, 0.60 * expected_size_px)
    for det in ordered:
        if all(np.hypot(det.x_px - u.x_px, det.y_px - u.y_px) >= min_dist for u in unique):
            unique.append(det)
    return unique


def _select_three_corners(
    detections: list[_Candidate],
    image_shape: tuple[int, int],
    exclude_bottom_frac: float,
) -> list[_Candidate]:
    if len(detections) < 3:
        return detections

    h, w = image_shape
    y_limit = int(round(h * (1.0 - exclude_bottom_frac)))
    corner_targets = {
        "TL": np.array([0.12 * w, 0.12 * h], dtype=np.float64),
        "BL": np.array([0.12 * w, 0.76 * h], dtype=np.float64),
        "BR": np.array([0.88 * w, 0.76 * h], dtype=np.float64),
    }
    quadrant_checks = {
        "TL": lambda x, y: x <= 0.5 * w and y <= 0.5 * h,
        "BL": lambda x, y: x <= 0.5 * w and y >= 0.5 * h,
        "BR": lambda x, y: x >= 0.5 * w and y >= 0.5 * h,
    }

    used: set[int] = set()
    picked: list[_Candidate] = []
    for label in ("TL", "BL", "BR"):
        target = corner_targets[label]
        best_idx = -1
        best_cost = float("inf")

        # Pass 1: enforce quadrant.
        for idx, det in enumerate(detections):
            if idx in used or det.y_px >= y_limit:
                continue
            if not quadrant_checks[label](det.x_px, det.y_px):
                continue
            dist = float(np.hypot(det.x_px - target[0], det.y_px - target[1]))
            # Score bonus: a perfect-score detection can be treated as if it were
            # up to one fiducial-bbox width closer to the ideal corner position.
            # Use the detection's own bbox size as reference, NOT the image
            # dimensions (the previous max(w,h) led to bonus ~600 px which
            # overwhelmed the geometric distance term entirely).
            fid_span = float(max(det.bbox_px[2], det.bbox_px[3]))
            score_bonus = 0.35 * max(0.0, det.score) * fid_span
            cost = dist - score_bonus
            if cost < best_cost:
                best_cost = cost
                best_idx = idx

        # Pass 2: relax quadrant if needed.
        if best_idx < 0:
            for idx, det in enumerate(detections):
                if idx in used or det.y_px >= y_limit:
                    continue
                dist = float(np.hypot(det.x_px - target[0], det.y_px - target[1]))
                fid_span = float(max(det.bbox_px[2], det.bbox_px[3]))
                score_bonus = 0.25 * max(0.0, det.score) * fid_span
                cost = dist - score_bonus
                if cost < best_cost:
                    best_cost = cost
                    best_idx = idx

        if best_idx >= 0:
            used.add(best_idx)
            picked.append(detections[best_idx])

    # Prefer a clearly stronger same-quadrant candidate if the geometric corner
    # target locked onto a weaker nearby peak.
    refined: list[_Candidate] = []
    used_refined: set[int] = set()
    labels = ("TL", "BL", "BR")
    for label, current in zip(labels, picked, strict=False):
        best = current
        for idx, det in enumerate(detections):
            if idx in used_refined:
                continue
            if not quadrant_checks[label](det.x_px, det.y_px):
                continue
            if det.score >= best.score + 0.08:
                best = det
        refined.append(best)
        for idx, det in enumerate(detections):
            if det is best:
                used_refined.add(idx)
                break
    if len(refined) == 3:
        picked = refined

    if len(picked) == 3:
        # Canonicalize as TL, BL, BR in image coordinates (y down).
        arr = np.array([[d.x_px, d.y_px] for d in picked], dtype=np.float64)
        br_idx = int(np.argmax(arr[:, 0]))
        left_idx = [i for i in range(3) if i != br_idx]
        tl_idx = left_idx[int(np.argmin(arr[left_idx, 1]))]
        bl_idx = left_idx[int(np.argmax(arr[left_idx, 1]))]
        return [picked[tl_idx], picked[bl_idx], picked[br_idx]]
    return sorted(detections, key=lambda d: d.score, reverse=True)[: min(3, len(detections))]


def _triangle_is_plausible(detections: list[_Candidate]) -> bool:
    """Reject near-collinear or tiny 3-mark sets before registration."""
    if len(detections) != 3:
        return False
    pts = np.array([[d.x_px, d.y_px] for d in detections], dtype=np.float64)
    sides = np.array(
        [
            float(np.linalg.norm(pts[1] - pts[0])),
            float(np.linalg.norm(pts[2] - pts[1])),
            float(np.linalg.norm(pts[0] - pts[2])),
        ],
        dtype=np.float64,
    )
    if float(np.min(sides)) < 8.0:
        return False
    area = 0.5 * abs(
        float(
            pts[0, 0] * (pts[1, 1] - pts[2, 1])
            + pts[1, 0] * (pts[2, 1] - pts[0, 1])
            + pts[2, 0] * (pts[0, 1] - pts[1, 1])
        )
    )
    return area > 0.05 * float(np.max(sides) ** 2)


def _best_plausible_triangle(detections: list[_Candidate]) -> list[_Candidate] | None:
    """Pick the highest-scoring non-degenerate triangle from extra candidates."""
    if len(detections) < 3:
        return None
    ranked = sorted(detections, key=lambda d: d.score, reverse=True)[:12]
    best: list[_Candidate] | None = None
    best_score = -1.0
    for comb in combinations(range(len(ranked)), 3):
        picks = [ranked[i] for i in comb]
        if not _triangle_is_plausible(picks):
            continue
        score = float(sum(d.score for d in picks))
        if score > best_score:
            best_score = score
            best = picks
    return best


def detect_fiducials(image: np.ndarray, config: FiducialSpec) -> list[FiducialDetection]:
    """Detect cross-in-box fiducials and return subpixel centers with confidence."""
    if config.expected_size_px <= 0:
        raise ValueError("config.expected_size_px must be positive")
    if not (0.0 <= config.exclude_bottom_frac < 1.0):
        raise ValueError("config.exclude_bottom_frac must be in [0, 1).")

    gray = _to_uint8_gray(image)
    target_count = (
        3
        if (config.corner_mode == "tl_bl_br" and config.expected_count <= 0)
        else config.expected_count
    )
    relaxed_scores: list[float] = [config.min_score]
    if target_count and target_count > 0:
        relaxed_scores.extend(
            [
                max(0.15, 0.85 * config.min_score),
                max(0.12, 0.70 * config.min_score),
            ]
        )

    deduped: list[_Candidate] = []
    for min_score in relaxed_scores:
        raw = _extract_template_candidates(
            image_gray=gray,
            expected_size_px=config.expected_size_px,
            min_score=min_score,
            min_contrast=config.min_contrast,
        )
        deduped = _dedupe_candidates(raw, expected_size_px=config.expected_size_px)
        if target_count <= 0 or len(deduped) >= target_count:
            break

    if config.corner_mode == "tl_bl_br":
        picked = _select_three_corners(
            deduped,
            image_shape=(gray.shape[0], gray.shape[1]),
            exclude_bottom_frac=config.exclude_bottom_frac,
        )
        if len(picked) == 3 and not _triangle_is_plausible(picked):
            replacement = _best_plausible_triangle(deduped)
            if replacement is not None:
                picked = _select_three_corners(
                    replacement,
                    image_shape=(gray.shape[0], gray.shape[1]),
                    exclude_bottom_frac=config.exclude_bottom_frac,
                )
    else:
        picked = deduped

    if config.expected_count > 0:
        picked = picked[: config.expected_count]
    if config.max_detections > 0:
        picked = picked[: config.max_detections]

    return [
        FiducialDetection(x_px=p.x_px, y_px=p.y_px, score=p.score, bbox_px=p.bbox_px)
        for p in picked
    ]


def refine_fiducial_centers(
    image: np.ndarray,
    initial_points_px: np.ndarray,
    window_size_px: int,
) -> np.ndarray:
    """Refine fiducial centers from initial guesses using local cross profiles."""
    if window_size_px < 9:
        raise ValueError("window_size_px must be >= 9")
    points = np.asarray(initial_points_px, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("initial_points_px must be an Nx2 array.")

    gray = _to_uint8_gray(image)
    h, w = gray.shape
    half = int(round(window_size_px / 2))
    refined = points.copy()

    for i, (x, y) in enumerate(points):
        cx = int(round(x))
        cy = int(round(y))
        x0 = max(0, cx - half)
        y0 = max(0, cy - half)
        x1 = min(w, cx + half + 1)
        y1 = min(h, cy + half + 1)
        if (x1 - x0) < 9 or (y1 - y0) < 9:
            continue
        roi = gray[y0:y1, x0:x1]
        rx, ry, _ = _estimate_cross_center_subpixel(roi)
        refined[i, 0] = float(x0 + rx)
        refined[i, 1] = float(y0 + ry)

    return refined


def extract_fiducial_geometry(
    image: np.ndarray,
    detections: list[FiducialDetection],
    ids: list[str] | None = None,
) -> list[FiducialGeometry]:
    """Extract cross/box geometry and local quality metrics for each fiducial."""
    gray = _to_uint8_gray(image)
    out: list[FiducialGeometry] = []
    for i, det in enumerate(detections):
        fid_id = ids[i] if ids is not None and i < len(ids) else str(i)
        x0, y0, w, h = det.bbox_px
        x1 = min(gray.shape[1], max(0, x0 + w))
        y1 = min(gray.shape[0], max(0, y0 + h))
        x0c = max(0, x0)
        y0c = max(0, y0)
        roi = gray[y0c:y1, x0c:x1]
        contrast = 0.0 if roi.size == 0 else float(np.std(roi)) / 255.0

        box_x = float(x0 + 0.5 * (w - 1.0))
        box_y = float(y0 + 0.5 * (h - 1.0))
        out.append(
            FiducialGeometry(
                id=str(fid_id),
                cross_x_px=float(det.x_px),
                cross_y_px=float(det.y_px),
                box_x_px=box_x,
                box_y_px=box_y,
                offset_x_px=float(det.x_px - box_x),
                offset_y_px=float(det.y_px - box_y),
                box_w_px=int(w),
                box_h_px=int(h),
                score=float(det.score),
                local_contrast=float(contrast),
            )
        )
    return out


def annotate_fiducials(image: np.ndarray, detections: list[FiducialDetection]) -> np.ndarray:
    """Return an annotated BGR image with fiducial detections."""
    if image.ndim == 2:
        annotated = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 3:
        annotated = image.copy()
    elif image.ndim == 3 and image.shape[2] == 4:
        annotated = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        raise ValueError("Unsupported image shape for annotation")

    for idx, detection in enumerate(detections):
        x, y, w, h = detection.bbox_px
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 220, 255), 2)
        center = (int(round(detection.x_px)), int(round(detection.y_px)))
        cv2.drawMarker(
            annotated, center, (0, 0, 255), markerType=cv2.MARKER_CROSS, markerSize=12, thickness=2
        )
        cv2.putText(
            annotated,
            f"{idx}: {detection.score:.2f}",
            (x, max(0, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    return annotated
