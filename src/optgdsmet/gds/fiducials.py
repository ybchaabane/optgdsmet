"""Automatic fiducial center inference from ingested GDS raster."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# ── sub-pixel helpers ────────────────────────────────────────────────────────


def _quadratic_subpixel_peak(profile: np.ndarray, index: int) -> float:
    """Refine a discrete argmax to sub-pixel precision using a quadratic fit."""
    if index <= 0 or index >= len(profile) - 1:
        return float(index)
    y0, y1, y2 = float(profile[index - 1]), float(profile[index]), float(profile[index + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-9:
        return float(index)
    delta = 0.5 * (y0 - y2) / denom
    return float(index) + float(np.clip(delta, -1.0, 1.0))


@dataclass(frozen=True)
class InferredGDSFiducials:
    """Auto-inferred GDS fiducial centers in both pixel and micron coordinates."""

    ids: list[str]
    points_px: np.ndarray
    points_um: np.ndarray
    debug_overlay_bgr: np.ndarray


@dataclass(frozen=True)
class FiducialRegions:
    """Fiducial crop boxes and the matching exclusion mask."""

    ids: list[str]
    boxes_px: list[tuple[int, int, int, int]]
    exclusion_mask: np.ndarray


def _px_to_um(points_px: np.ndarray, pixel_to_gds_affine: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_px, dtype=np.float64)
    hom = np.column_stack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
    out = (pixel_to_gds_affine @ hom.T).T
    return out[:, :2]


def infer_corner_fiducials_from_gds_mask(
    mask: np.ndarray,
    pixel_to_gds_affine: np.ndarray,
    min_component_area_px: int = 40,
) -> InferredGDSFiducials:
    """Infer TL/BL/BR fiducial centers from connected components near corners."""
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")
    if pixel_to_gds_affine.shape != (3, 3):
        raise ValueError("pixel_to_gds_affine must be 3x3")

    binary = (mask > 0).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n_labels <= 1:
        raise ValueError("No connected components found in GDS mask.")

    h, w = binary.shape
    corner_targets = {
        "TL": np.array([0.08 * w, 0.08 * h], dtype=np.float64),
        "BL": np.array([0.08 * w, 0.92 * h], dtype=np.float64),
        "BR": np.array([0.92 * w, 0.92 * h], dtype=np.float64),
    }
    quadrant_checks = {
        "TL": lambda x, y: x <= 0.5 * w and y <= 0.5 * h,
        "BL": lambda x, y: x <= 0.5 * w and y >= 0.5 * h,
        "BR": lambda x, y: x >= 0.5 * w and y >= 0.5 * h,
    }

    candidate_idx = [
        i for i in range(1, n_labels) if int(stats[i, cv2.CC_STAT_AREA]) >= min_component_area_px
    ]
    if not candidate_idx:
        raise ValueError("No sufficiently large connected components found for fiducial inference.")

    def _bbox_center(idx: int) -> tuple[float, float]:
        x = float(stats[idx, cv2.CC_STAT_LEFT])
        y = float(stats[idx, cv2.CC_STAT_TOP])
        bw = float(stats[idx, cv2.CC_STAT_WIDTH])
        bh = float(stats[idx, cv2.CC_STAT_HEIGHT])
        return x + 0.5 * (bw - 1.0), y + 0.5 * (bh - 1.0)

    def _cross_center(idx: int) -> tuple[float, float]:
        """Estimate cross center within fiducial ROI, avoiding frame/corner-box bias.

        Uses the same centroid convention as the image-side fiducial detector:
        sub-pixel quadratic refinement of the projection-profile peak, blended
        55 % with the component bounding-box center (45 %).  This ensures both
        sides of the affine equation share the same systematic centroid
        definition so the 3-point exact solve is unbiased.
        """
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])

        # Bounding-box center (pixel-center convention: first pixel has index 0).
        bbox_cx, bbox_cy = _bbox_center(idx)

        roi = binary[y : y + bh, x : x + bw].astype(np.uint8)

        # Focus on middle 64 % window to suppress outer box frame and corner tabs.
        win_w = max(9, int(round(0.64 * bw)))
        win_h = max(9, int(round(0.64 * bh)))
        x0 = max(0, (bw - win_w) // 2)
        y0 = max(0, (bh - win_h) // 2)
        core = roi[y0 : y0 + win_h, x0 : x0 + win_w]
        core_fill = float(np.mean(core))
        if core_fill > 0.45:
            # Not cross-like (likely a filled/asymmetric blob in synthetic/debug
            # cases).  Return bbox center without blending, matching image-side
            # bbox-fallback behavior.
            return bbox_cx, bbox_cy

        col_profile = core.sum(axis=0).astype(np.float32)
        row_profile = core.sum(axis=1).astype(np.float32)
        if col_profile.size == 0 or row_profile.size == 0:
            return bbox_cx, bbox_cy

        # Prefer peaks near the middle to avoid selecting frame lines.
        cx_mid = 0.5 * (col_profile.size - 1.0)
        cy_mid = 0.5 * (row_profile.size - 1.0)
        col_prior = np.exp(
            -0.5
            * (
                (np.arange(col_profile.size, dtype=np.float32) - cx_mid)
                / max(2.0, 0.20 * col_profile.size)
            )
            ** 2
        )
        row_prior = np.exp(
            -0.5
            * (
                (np.arange(row_profile.size, dtype=np.float32) - cy_mid)
                / max(2.0, 0.20 * row_profile.size)
            )
            ** 2
        )

        weighted_col = col_profile * col_prior
        weighted_row = row_profile * row_prior

        ci = int(np.argmax(weighted_col))
        ri = int(np.argmax(weighted_row))

        # Sub-pixel quadratic refinement — mirrors _quadratic_subpixel_peak in
        # vision/fiducials.py so GDS and image sides share identical precision.
        cx_sub = _quadratic_subpixel_peak(weighted_col, ci)
        cy_sub = _quadratic_subpixel_peak(weighted_row, ri)

        # Cross center in full raster pixel coordinates.
        cx_cross = float(x + x0) + cx_sub
        cy_cross = float(y + y0) + cy_sub

        # 55 / 45 blend matching the image-side detector.  Both sides of the
        # affine equation now use the same centroid definition so the 3-point
        # exact solve is unbiased.
        cx = 0.55 * cx_cross + 0.45 * bbox_cx
        cy = 0.55 * cy_cross + 0.45 * bbox_cy
        return cx, cy

    min_corner_span = max(12.0, 0.03 * min(float(h), float(w)))

    def _is_plausible_fid_shape(idx: int) -> bool:
        bw = float(stats[idx, cv2.CC_STAT_WIDTH])
        bh = float(stats[idx, cv2.CC_STAT_HEIGHT])
        area = float(stats[idx, cv2.CC_STAT_AREA])
        if bw < 8 or bh < 8:
            return False
        if min(bw, bh) < min_corner_span:
            return False
        ar = bw / max(bh, 1.0)
        fill = area / max(1.0, bw * bh)
        if ar < 0.55 or ar > 1.8:
            return False
        return fill >= 0.05

    selected: dict[str, int] = {}
    used: set[int] = set()
    corner_dist_limit = 0.36 * float(np.hypot(w, h))
    for label in ("TL", "BL", "BR"):
        best_idx = -1
        target = corner_targets[label]
        nearby: list[tuple[float, int]] = []
        ref_span: float | None = None
        if label == "BR" and "TL" in selected and "BL" in selected:
            tl = selected["TL"]
            bl = selected["BL"]
            tl_span = min(float(stats[tl, cv2.CC_STAT_WIDTH]), float(stats[tl, cv2.CC_STAT_HEIGHT]))
            bl_span = min(float(stats[bl, cv2.CC_STAT_WIDTH]), float(stats[bl, cv2.CC_STAT_HEIGHT]))
            ref_span = 0.5 * (tl_span + bl_span)
        for idx in candidate_idx:
            if idx in used:
                continue
            if not _is_plausible_fid_shape(idx):
                continue
            cx, cy = _bbox_center(idx)
            if not quadrant_checks[label](cx, cy):
                continue
            dist = float(np.hypot(cx - target[0], cy - target[1]))
            if dist > corner_dist_limit:
                continue
            if ref_span is not None:
                span = min(
                    float(stats[idx, cv2.CC_STAT_WIDTH]), float(stats[idx, cv2.CC_STAT_HEIGHT])
                )
                if span < 0.65 * ref_span or span > 1.55 * ref_span:
                    continue
            nearby.append((dist, idx))
        if nearby:
            nearby.sort(key=lambda t: t[0])
            # Keep candidates very close to the best corner distance first.
            d0 = nearby[0][0]
            band = max(12.0, 0.02 * min(float(h), float(w)))
            tight = [idx for dist, idx in nearby if dist <= d0 + band]
            if ref_span is not None:
                # Prefer component scale consistent with TL/BL fiducials.
                best_idx = min(
                    tight,
                    key=lambda i: abs(
                        min(float(stats[i, cv2.CC_STAT_WIDTH]), float(stats[i, cv2.CC_STAT_HEIGHT]))
                        - ref_span
                    ),
                )
            else:
                # Otherwise prefer larger corner component.
                best_idx = max(
                    tight,
                    key=lambda i: float(stats[i, cv2.CC_STAT_WIDTH] * stats[i, cv2.CC_STAT_HEIGHT]),
                )
        else:
            best_idx = -1
        if best_idx < 0:
            raise ValueError(f"Could not infer {label} fiducial from GDS mask.")
        selected[label] = best_idx
        used.add(best_idx)

    # Use the inferred cross center so image-side and GDS-side fiducials share
    # the same geometric definition (cross intersection, not box center).
    points_raw = np.array(
        [list(_cross_center(selected[k])) for k in ("TL", "BL", "BR")], dtype=np.float64
    )
    # Canonicalize as TL, BL, BR in raster coordinates (y down).
    br_idx = int(np.argmax(points_raw[:, 0]))
    left_idx = [i for i in range(3) if i != br_idx]
    tl_idx = left_idx[int(np.argmin(points_raw[left_idx, 1]))]
    bl_idx = left_idx[int(np.argmax(points_raw[left_idx, 1]))]
    order = [tl_idx, bl_idx, br_idx]
    points_px = points_raw[order]
    ids = ["TL", "BL", "BR"]
    points_um = _px_to_um(points_px, pixel_to_gds_affine=pixel_to_gds_affine)

    debug = cv2.cvtColor((binary * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for fid, (cx, cy) in zip(ids, points_px, strict=False):
        center = (int(round(cx)), int(round(cy)))
        cv2.drawMarker(debug, center, (0, 0, 255), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
        text_size, _ = cv2.getTextSize(fid, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        text_origin = (center[0] - text_size[0] // 2, max(text_size[1] + 2, center[1] - 14))
        cv2.putText(
            debug, fid, text_origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA
        )

    return InferredGDSFiducials(
        ids=ids, points_px=points_px, points_um=points_um, debug_overlay_bgr=debug
    )


def find_fiducial_regions(
    mask: np.ndarray,
    pixel_to_gds_affine: np.ndarray,
    pad_px: int = 12,
) -> FiducialRegions | None:
    """Find padded crop boxes around inferred corner fiducials.

    Returns ``None`` when the layout has no usable corner marks. The exclusion
    mask is 1 inside each padded box and 0 elsewhere.
    """
    try:
        inferred = infer_corner_fiducials_from_gds_mask(
            mask,
            pixel_to_gds_affine=pixel_to_gds_affine,
        )
    except ValueError:
        return None

    binary = (np.asarray(mask) > 0).astype(np.uint8)
    height, width = binary.shape
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    exclusion = np.zeros((height, width), dtype=np.uint8)
    boxes: list[tuple[int, int, int, int]] = []
    for cx, cy in inferred.points_px:
        nearest = -1
        nearest_dist = float("inf")
        for label_idx in range(1, n_labels):
            dist = float(np.hypot(centroids[label_idx, 0] - cx, centroids[label_idx, 1] - cy))
            if dist < nearest_dist:
                nearest_dist = dist
                nearest = label_idx
        if nearest < 0:
            continue
        span = max(
            int(stats[nearest, cv2.CC_STAT_WIDTH]),
            int(stats[nearest, cv2.CC_STAT_HEIGHT]),
            16,
        )
        x0 = width
        y0 = height
        x1 = 0
        y1 = 0
        found = False
        for label_idx in range(1, n_labels):
            dist = float(np.hypot(centroids[label_idx, 0] - cx, centroids[label_idx, 1] - cy))
            if dist > 0.85 * span:
                continue
            x = int(stats[label_idx, cv2.CC_STAT_LEFT])
            y = int(stats[label_idx, cv2.CC_STAT_TOP])
            bw = int(stats[label_idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
            x0 = min(x0, x)
            y0 = min(y0, y)
            x1 = max(x1, x + bw)
            y1 = max(y1, y + bh)
            found = True
        if not found:
            continue
        x0 = max(0, x0 - pad_px)
        y0 = max(0, y0 - pad_px)
        x1 = min(width, x1 + pad_px)
        y1 = min(height, y1 + pad_px)
        boxes.append((x0, y0, x1 - x0, y1 - y0))
        exclusion[y0:y1, x0:x1] = 1
    if len(boxes) != 3:
        return None
    return FiducialRegions(ids=list(inferred.ids), boxes_px=boxes, exclusion_mask=exclusion)


def apply_exclusion_mask(mask: np.ndarray, exclusion_mask: np.ndarray | None) -> np.ndarray:
    """Zero pixels that fall inside an exclusion mask."""
    out = np.asarray(mask).copy()
    if exclusion_mask is None:
        return out
    if out.shape[:2] != exclusion_mask.shape:
        raise ValueError("exclusion_mask shape must match mask")
    out[exclusion_mask > 0] = 0
    return out


def point_in_exclusion(
    point_um: tuple[float, float],
    exclusion_mask: np.ndarray,
    bbox_um: tuple[float, float, float, float],
    pixel_size_um: float,
) -> bool:
    """Return True when a GDS point falls inside a fiducial exclusion box."""
    xmin, _, _, ymax = bbox_um
    col = int(np.floor((float(point_um[0]) - xmin) / pixel_size_um))
    row = int(np.floor((ymax - float(point_um[1])) / pixel_size_um))
    if row < 0 or col < 0 or row >= exclusion_mask.shape[0] or col >= exclusion_mask.shape[1]:
        return False
    return bool(exclusion_mask[row, col] > 0)


def gap_touches_exclusion(
    center_a_um: tuple[float, float] | None,
    center_b_um: tuple[float, float] | None,
    exclusion_mask: np.ndarray,
    bbox_um: tuple[float, float, float, float],
    pixel_size_um: float,
) -> bool:
    """Return True when a gap belongs to a fiducial control rather than the device."""
    if center_a_um is not None and point_in_exclusion(
        center_a_um, exclusion_mask, bbox_um, pixel_size_um
    ):
        return True
    if center_b_um is not None and point_in_exclusion(
        center_b_um, exclusion_mask, bbox_um, pixel_size_um
    ):
        return True
    if center_a_um is None or center_b_um is None:
        return False
    midpoint = (
        0.5 * (float(center_a_um[0]) + float(center_b_um[0])),
        0.5 * (float(center_a_um[1]) + float(center_b_um[1])),
    )
    return point_in_exclusion(midpoint, exclusion_mask, bbox_um, pixel_size_um)
