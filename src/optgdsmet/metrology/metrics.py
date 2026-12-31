"""Fabrication metrics computation and data structures."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

LOGGER = logging.getLogger(__name__)


# ── Data structures ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class IslandHoleFidelity:
    """Pass/fail fidelity for a single small connected feature."""

    feature_id: str
    feature_type: str  # "island" or "hole"
    design_area_um2: float
    present: bool  # Feature detected in printed geometry
    overlap_ratio: float  # Intersection / design area ∈ [0, 1]
    centroid_shift_um: float  # Distance design centroid → printed centroid (µm)
    design_centroid_x_um: float
    design_centroid_y_um: float


@dataclass
class FabricationMetrics:
    """Comprehensive summary metrics for one aligned sample."""

    # ── Edge-distance (warped SEM edges vs. GDS mask) ─────────────────────
    edge_distance_signed_mean_um: float = float("nan")
    edge_distance_signed_median_um: float = float("nan")
    edge_distance_mean_abs_um: float = float("nan")
    edge_distance_median_abs_um: float = float("nan")
    edge_distance_p95_abs_um: float = float("nan")
    edge_distance_max_abs_um: float = float("nan")
    edge_count: int = 0
    edge_inside_count: int = 0
    edge_outside_count: int = 0

    # ── CD / linewidth (from edge_cd) ─────────────────────────────────────
    cd_bias_mean_um: float = float("nan")
    cd_bias_median_um: float = float("nan")
    cd_bias_std_um: float = float("nan")
    cd_bias_nm: float = float("nan")  # backwards-compat scalar (nm)
    cd_feature_count: int = 0

    # ── Gap metrology (from edge_cd) ──────────────────────────────────────
    gap_bias_mean_um: float = float("nan")
    gap_bias_median_um: float = float("nan")
    gap_bias_nm: float = float("nan")  # backwards-compat scalar (nm)
    gap_count: int = 0

    # ── Global best-fit bias (from gds_compare) ───────────────────────────
    global_best_fit_bias_um: float = float("nan")
    global_best_fit_bias_nm: float = float("nan")  # backwards-compat scalar
    xor_area_um2: float = float("nan")
    iou: float = float("nan")
    dice: float = float("nan")

    # ── Corner-tip / edge retreat (from gds_compare) ──────────────────────
    corner_rounding_proxy_mean_um: float = float("nan")
    corner_rounding_proxy_nm: float = float("nan")  # backwards-compat scalar

    # ── Island / hole fidelity ────────────────────────────────────────────
    island_count: int = 0
    island_present_count: int = 0
    island_mean_overlap_ratio: float = float("nan")
    island_mean_centroid_shift_um: float = float("nan")
    hole_count: int = 0
    hole_present_count: int = 0
    hole_mean_overlap_ratio: float = float("nan")
    hole_mean_centroid_shift_um: float = float("nan")

    # ── Fab rules: thickness, gap, radius, area ───────────────────────────
    design_min_thickness_um: float = float("nan")
    design_p5_thickness_um: float = float("nan")
    design_min_gap_um: float = float("nan")
    design_p5_gap_um: float = float("nan")
    design_min_radius_um: float = float("nan")
    design_min_radius_abs_um: float = float("nan")
    design_min_area_um2: float = float("nan")
    design_min_hole_area_um2: float = float("nan")
    print_min_thickness_um: float = float("nan")
    print_p5_thickness_um: float = float("nan")
    print_min_gap_um: float = float("nan")
    print_p5_gap_um: float = float("nan")
    print_min_radius_um: float = float("nan")
    print_min_radius_abs_um: float = float("nan")
    print_min_area_um2: float = float("nan")
    print_min_hole_area_um2: float = float("nan")
    min_thickness_delta_um: float = float("nan")
    min_gap_delta_um: float = float("nan")
    min_radius_delta_um: float = float("nan")
    fiducial_iou: float = float("nan")
    fiducial_min_thickness_um: float = float("nan")
    fiducial_overlay_median_um: float = float("nan")
    iou_with_fiducials: float = float("nan")

    # ── Per-feature detail lists ──────────────────────────────────────────
    island_hole_details: list[IslandHoleFidelity] = field(default_factory=list)


# ── Island / hole fidelity ────────────────────────────────────────────────────


def _component_centroid_um(
    mask: np.ndarray,
    pixel_size_um: float,
    bbox_um: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Compute centroid of a binary mask region in GDS µm."""
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return float("nan"), float("nan")
    col_center = float(np.mean(xs))
    row_center = float(np.mean(ys))
    xmin, _, _, ymax = bbox_um
    x_um = xmin + (col_center + 0.5) * pixel_size_um
    y_um = ymax - (row_center + 0.5) * pixel_size_um
    return x_um, y_um


def compute_island_hole_fidelity(
    design_mask: np.ndarray,
    printed_mask: np.ndarray,
    pixel_size_um: float,
    bbox_um: tuple[float, float, float, float],
    max_island_area_um2: float = 2.0,
    min_component_area_px: int = 4,
) -> list[IslandHoleFidelity]:
    """Detect isolated islands and holes in design and check if they survive in print.

    Parameters
    ----------
    design_mask:
        Binary GDS design raster (0/1 or 0/255), same grid as ``printed_mask``.
    printed_mask:
        Binary raster extracted from the warped SEM image (e.g. from
        ``extract_printed_gds_from_warped``).
    pixel_size_um:
        Physical pixel size in µm.
    bbox_um:
        (xmin, ymin, xmax, ymax) of the raster in GDS coordinates.
    max_island_area_um2:
        Features (foreground OR background holes) with area at or below this
        threshold are analysed for fidelity.
    min_component_area_px:
        Components smaller than this (pixels) are ignored as noise.
    """
    try:
        import cv2
    except ImportError:
        LOGGER.warning("cv2 not available – skipping island/hole fidelity")
        return []

    px_area = pixel_size_um**2
    area_threshold_px = max_island_area_um2 / px_area

    design_bin = (np.asarray(design_mask, dtype=np.uint8) > 0).astype(np.uint8)
    printed_bin = (np.asarray(printed_mask, dtype=np.uint8) > 0).astype(np.uint8)

    if design_bin.shape != printed_bin.shape:
        LOGGER.warning(
            "Design mask shape %s != printed mask shape %s – skipping island/hole fidelity",
            design_bin.shape,
            printed_bin.shape,
        )
        return []

    results: list[IslandHoleFidelity] = []

    for feature_type, fg_mask, comparison_mask in [
        ("island", design_bin, printed_bin),
        ("hole", 1 - design_bin, 1 - printed_bin),
    ]:
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
        for label_idx in range(1, n_labels):
            area_px = int(stats[label_idx, cv2.CC_STAT_AREA])
            if area_px < min_component_area_px:
                continue
            if area_px > area_threshold_px:
                continue

            component_mask = (labels == label_idx).astype(np.uint8)
            design_cx, design_cy = _component_centroid_um(component_mask, pixel_size_um, bbox_um)
            design_area_um2 = float(area_px) * px_area

            # Intersection of design component with printed equivalent region.
            intersection_px = int(np.sum((component_mask > 0) & (comparison_mask > 0)))
            overlap_ratio = float(intersection_px) / max(1.0, float(area_px))
            present = overlap_ratio >= 0.3

            # Centroid shift between design and printed component.
            if present and intersection_px > 0:
                printed_roi = ((component_mask > 0) & (comparison_mask > 0)).astype(np.uint8)
                printed_cx, printed_cy = _component_centroid_um(printed_roi, pixel_size_um, bbox_um)
                centroid_shift = float(np.hypot(printed_cx - design_cx, printed_cy - design_cy))
            else:
                centroid_shift = float("nan")

            fid = f"{feature_type}_{len(results):04d}"
            results.append(
                IslandHoleFidelity(
                    feature_id=fid,
                    feature_type=feature_type,
                    design_area_um2=design_area_um2,
                    present=present,
                    overlap_ratio=overlap_ratio,
                    centroid_shift_um=centroid_shift,
                    design_centroid_x_um=design_cx,
                    design_centroid_y_um=design_cy,
                )
            )

    return results


# ── Main compute_metrics entry-point ─────────────────────────────────────────


def compute_metrics(
    warped_image: np.ndarray,
    design_mask: np.ndarray,
    pixel_size_um: float,
    bbox_um: tuple[float, float, float, float],
    *,
    printed_mask: np.ndarray | None = None,
    feature_measurements: list | None = None,
    gap_measurements: list | None = None,
    gds_compare_result=None,
    edge_distance_summary=None,
    fab_rules=None,
    max_island_area_um2: float = 2.0,
) -> FabricationMetrics:
    """Assemble a :class:`FabricationMetrics` from pre-computed sub-results.

    All sub-results (edge distance, CD, gap, GDS compare) are computed
    upstream in the CLI pipeline and passed in here for aggregation.  This
    avoids duplicating expensive computations.

    Parameters
    ----------
    warped_image:
        Warped SEM image in GDS pixel frame.
    design_mask:
        Binary GDS design raster on the same grid.
    pixel_size_um:
        Physical pixel size shared by the rasters.
    bbox_um:
        (xmin, ymin, xmax, ymax) bounding box in GDS microns.
    printed_mask:
        Binary printed-geometry raster (optional).  Required for island/hole
        fidelity analysis.
    feature_measurements:
        List of :class:`~optgdsmet.metrology.edge_cd.FeatureMeasurement`.
    gap_measurements:
        List of :class:`~optgdsmet.metrology.edge_cd.GapMeasurement`.
    gds_compare_result:
        :class:`~optgdsmet.metrology.gds_compare.GdsCompareResult` (optional).
    fab_rules:
        Optional :class:`~optgdsmet.metrology.fab_rules.FabRuleResult`.
    edge_distance_summary:
        Optional precomputed :class:`~optgdsmet.metrology.edge_distance.EdgeDistanceSummary`.
        When omitted, edges are detected on ``warped_image`` without the
        design-neighborhood filter used by the CLI.
    max_island_area_um2:
        Area threshold for island/hole fidelity analysis (µm²).
    """
    from optgdsmet.metrology.edge_distance import compute_signed_edge_distance_um
    from optgdsmet.reports.qc import detect_microscope_edges

    # ── Edge distance ─────────────────────────────────────────────────────
    if edge_distance_summary is not None:
        s = edge_distance_summary
    else:
        edge_mask = detect_microscope_edges(warped_image)
        ed = compute_signed_edge_distance_um(
            edge_mask=edge_mask,
            design_mask=design_mask,
            pixel_size_um=pixel_size_um,
        )
        s = ed.summary

    # ── CD measurements ───────────────────────────────────────────────────
    cd_bias_mean = float("nan")
    cd_bias_median = float("nan")
    cd_bias_std = float("nan")
    cd_bias_nm = float("nan")
    cd_count = 0
    if feature_measurements:
        biases = [m.width_bias_um for m in feature_measurements]
        valid = [b for b in biases if np.isfinite(b)]
        if valid:
            cd_bias_mean = float(np.mean(valid))
            cd_bias_median = float(np.median(valid))
            cd_bias_std = float(np.std(valid))
            cd_bias_nm = cd_bias_mean * 1000.0
        cd_count = len(feature_measurements)

    # ── Gap measurements ──────────────────────────────────────────────────
    gap_bias_mean = float("nan")
    gap_bias_median = float("nan")
    gap_bias_nm = float("nan")
    gap_count = 0
    if gap_measurements:
        gap_biases = [m.gap_bias_um for m in gap_measurements]
        valid_gaps = [b for b in gap_biases if np.isfinite(b)]
        if valid_gaps:
            gap_bias_mean = float(np.mean(valid_gaps))
            gap_bias_median = float(np.median(valid_gaps))
            gap_bias_nm = gap_bias_mean * 1000.0
        gap_count = len(gap_measurements)

    # ── GDS compare ───────────────────────────────────────────────────────
    best_fit_bias_um = float("nan")
    best_fit_bias_nm = float("nan")
    xor_area = float("nan")
    iou_val = float("nan")
    dice_val = float("nan")
    corner_proxy_mean = float("nan")
    corner_proxy_nm = float("nan")
    if gds_compare_result is not None:
        best_fit_bias_um = float(gds_compare_result.best_fit_bias_um)
        best_fit_bias_nm = best_fit_bias_um * 1000.0
        xor_area = float(gds_compare_result.xor_area_um2)
        iou_val = float(gds_compare_result.iou)
        dice_val = float(gds_compare_result.dice)
        corner_proxy_mean = float(gds_compare_result.corner_rounding_proxy_mean_um)
        corner_proxy_nm = (
            corner_proxy_mean * 1000.0 if np.isfinite(corner_proxy_mean) else float("nan")
        )

    # ── Island / hole fidelity ────────────────────────────────────────────
    island_hole: list[IslandHoleFidelity] = []
    if printed_mask is not None:
        island_hole = compute_island_hole_fidelity(
            design_mask=design_mask,
            printed_mask=printed_mask,
            pixel_size_um=pixel_size_um,
            bbox_um=bbox_um,
            max_island_area_um2=max_island_area_um2,
        )
    else:
        LOGGER.debug("printed_mask not supplied – skipping island/hole fidelity")

    islands = [f for f in island_hole if f.feature_type == "island"]
    holes = [f for f in island_hole if f.feature_type == "hole"]

    def _fmean(lst: list, attr: str) -> float:
        vals = [getattr(f, attr) for f in lst if np.isfinite(getattr(f, attr))]
        return float(np.mean(vals)) if vals else float("nan")

    return FabricationMetrics(
        # Edge distance
        edge_distance_signed_mean_um=float(s.signed_mean_um),
        edge_distance_signed_median_um=float(s.signed_median_um),
        edge_distance_mean_abs_um=float(s.mean_abs_um),
        edge_distance_median_abs_um=float(s.median_abs_um),
        edge_distance_p95_abs_um=float(s.p95_abs_um),
        edge_distance_max_abs_um=float(s.max_abs_um),
        edge_count=int(s.count),
        edge_inside_count=int(s.inside_count),
        edge_outside_count=int(s.outside_count),
        # CD
        cd_bias_mean_um=cd_bias_mean,
        cd_bias_median_um=cd_bias_median,
        cd_bias_std_um=cd_bias_std,
        cd_bias_nm=cd_bias_nm,
        cd_feature_count=cd_count,
        # Gap
        gap_bias_mean_um=gap_bias_mean,
        gap_bias_median_um=gap_bias_median,
        gap_bias_nm=gap_bias_nm,
        gap_count=gap_count,
        # GDS compare
        global_best_fit_bias_um=best_fit_bias_um,
        global_best_fit_bias_nm=best_fit_bias_nm,
        xor_area_um2=xor_area,
        iou=iou_val,
        dice=dice_val,
        corner_rounding_proxy_mean_um=corner_proxy_mean,
        corner_rounding_proxy_nm=corner_proxy_nm,
        # Island / hole
        island_count=len(islands),
        island_present_count=sum(1 for f in islands if f.present),
        island_mean_overlap_ratio=_fmean(islands, "overlap_ratio"),
        island_mean_centroid_shift_um=_fmean(islands, "centroid_shift_um"),
        hole_count=len(holes),
        hole_present_count=sum(1 for f in holes if f.present),
        hole_mean_overlap_ratio=_fmean(holes, "overlap_ratio"),
        hole_mean_centroid_shift_um=_fmean(holes, "centroid_shift_um"),
        island_hole_details=island_hole,
        **_fab_rule_fields(fab_rules),
    )


def _fab_rule_fields(fab_rules) -> dict[str, float]:
    """Copy fab-rule scalars onto FabricationMetrics fields."""
    names = (
        "design_min_thickness_um",
        "design_p5_thickness_um",
        "design_min_gap_um",
        "design_p5_gap_um",
        "design_min_radius_um",
        "design_min_radius_abs_um",
        "design_min_area_um2",
        "design_min_hole_area_um2",
        "print_min_thickness_um",
        "print_p5_thickness_um",
        "print_min_gap_um",
        "print_p5_gap_um",
        "print_min_radius_um",
        "print_min_radius_abs_um",
        "print_min_area_um2",
        "print_min_hole_area_um2",
        "min_thickness_delta_um",
        "min_gap_delta_um",
        "min_radius_delta_um",
    )
    values = {name: float("nan") for name in names}
    if fab_rules is None:
        return values
    for name, value in fab_rules.summary_rows():
        values[name] = float(value)
    return values
