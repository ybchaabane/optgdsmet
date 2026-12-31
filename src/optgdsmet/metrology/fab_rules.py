"""Fab-rule measurements: minimum thickness, gap, radius, and area."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter

from optgdsmet.io.metadata import write_metrics_metadata

_MIN_COMPONENT_AREA_PX = 4
_RADIUS_SMOOTH_UM = 0.10
_RADIUS_STRAIGHT_UM = 20.0
_BORDER_GAP_PX = 2
_MAX_GAP_UM = 5.0


@dataclass(frozen=True)
class FabRuleSample:
    """One local thickness, gap, or radius sample."""

    source: str
    kind: str
    x_um: float
    y_um: float
    value_um: float


@dataclass
class FabRuleSide:
    """Fab-rule scalars and samples for one mask."""

    min_thickness_um: float = float("nan")
    p5_thickness_um: float = float("nan")
    min_gap_um: float = float("nan")
    p5_gap_um: float = float("nan")
    min_radius_um: float = float("nan")
    min_radius_abs_um: float = float("nan")
    min_area_um2: float = float("nan")
    min_hole_area_um2: float = float("nan")
    thickness_map_um: np.ndarray | None = None
    gap_map_um: np.ndarray | None = None
    samples: list[FabRuleSample] = field(default_factory=list)


@dataclass
class FabRuleResult:
    """Design and optional print fab-rule measurements."""

    design: FabRuleSide
    printed: FabRuleSide | None = None
    pixel_size_um: float = 0.0
    radius_smooth_um: float = _RADIUS_SMOOTH_UM

    def summary_rows(self) -> list[tuple[str, float]]:
        rows = [
            ("design_min_thickness_um", self.design.min_thickness_um),
            ("design_p5_thickness_um", self.design.p5_thickness_um),
            ("design_min_gap_um", self.design.min_gap_um),
            ("design_p5_gap_um", self.design.p5_gap_um),
            ("design_min_radius_um", self.design.min_radius_um),
            ("design_min_radius_abs_um", self.design.min_radius_abs_um),
            ("design_min_area_um2", self.design.min_area_um2),
            ("design_min_hole_area_um2", self.design.min_hole_area_um2),
        ]
        if self.printed is not None:
            rows.extend(
                [
                    ("print_min_thickness_um", self.printed.min_thickness_um),
                    ("print_p5_thickness_um", self.printed.p5_thickness_um),
                    ("print_min_gap_um", self.printed.min_gap_um),
                    ("print_p5_gap_um", self.printed.p5_gap_um),
                    ("print_min_radius_um", self.printed.min_radius_um),
                    ("print_min_radius_abs_um", self.printed.min_radius_abs_um),
                    ("print_min_area_um2", self.printed.min_area_um2),
                    ("print_min_hole_area_um2", self.printed.min_hole_area_um2),
                    (
                        "min_thickness_delta_um",
                        self.printed.min_thickness_um - self.design.min_thickness_um,
                    ),
                    ("min_gap_delta_um", self.printed.min_gap_um - self.design.min_gap_um),
                    (
                        "min_radius_delta_um",
                        self.printed.min_radius_um - self.design.min_radius_um,
                    ),
                ]
            )
        return rows


def _as_binary(mask: np.ndarray) -> np.ndarray:
    return (np.asarray(mask) > 0).astype(np.uint8)


def _px_to_um(
    col: float,
    row: float,
    pixel_size_um: float,
    bbox_um: tuple[float, float, float, float],
) -> tuple[float, float]:
    xmin, _, _, ymax = bbox_um
    x_um = xmin + (float(col) + 0.5) * pixel_size_um
    y_um = ymax - (float(row) + 0.5) * pixel_size_um
    return x_um, y_um


def _drop_small_components(mask: np.ndarray, min_area_px: int) -> np.ndarray:
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    kept = np.zeros_like(mask)
    for label_idx in range(1, n_labels):
        if int(stats[label_idx, cv2.CC_STAT_AREA]) >= min_area_px:
            kept[labels == label_idx] = 1
    return kept


def _finite_min(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    return float(np.min(finite))


def _finite_percentile(values: np.ndarray, percentile: float) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    return float(np.percentile(finite, percentile))


def _component_areas_um2(mask: np.ndarray, pixel_size_um: float, *, holes: bool) -> np.ndarray:
    work = (1 - mask) if holes else mask
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(work, connectivity=8)
    height, width = mask.shape
    areas: list[float] = []
    px_area = pixel_size_um * pixel_size_um
    for label_idx in range(1, n_labels):
        area_px = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area_px < _MIN_COMPONENT_AREA_PX:
            continue
        if holes:
            x, y, w, h, _ = stats[label_idx]
            if x <= 0 or y <= 0 or x + w >= width or y + h >= height:
                continue
        areas.append(float(area_px) * px_area)
    return np.asarray(areas, dtype=np.float64)


def _disk_samples(
    mask: np.ndarray,
    pixel_size_um: float,
    bbox_um: tuple[float, float, float, float],
    *,
    source: str,
    kind: str,
    exclude_border_px: int = 0,
    max_value_um: float | None = None,
) -> tuple[np.ndarray, list[FabRuleSample]]:
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    peaks = (dt == maximum_filter(dt, size=3)) & (mask > 0) & (dt >= 1.0)
    if exclude_border_px > 0:
        peaks[:exclude_border_px, :] = False
        peaks[-exclude_border_px:, :] = False
        peaks[:, :exclude_border_px] = False
        peaks[:, -exclude_border_px:] = False
    values = 2.0 * dt * pixel_size_um
    if max_value_um is not None:
        peaks &= values <= float(max_value_um)
    samples: list[FabRuleSample] = []
    rows, cols = np.where(peaks)
    for row, col in zip(rows, cols, strict=False):
        x_um, y_um = _px_to_um(float(col), float(row), pixel_size_um, bbox_um)
        samples.append(
            FabRuleSample(
                source=source,
                kind=kind,
                x_um=x_um,
                y_um=y_um,
                value_um=float(values[row, col]),
            )
        )
    value_map = _local_disk_map(mask, dt, pixel_size_um, max_value_um=max_value_um)
    return value_map, samples


def _local_disk_map(
    mask: np.ndarray,
    dt: np.ndarray,
    pixel_size_um: float,
    max_value_um: float | None = None,
) -> np.ndarray:
    """Paint each pixel with the diameter of the largest inscribed disk covering it."""
    ridge = (dt >= maximum_filter(dt, size=3) - 1e-3) & (mask > 0) & (dt >= 1.0)
    value_map = np.zeros(mask.shape, dtype=np.float32)
    rows, cols = np.where(ridge)
    if rows.size:
        order = np.argsort(dt[rows, cols])
        for idx in order:
            row = int(rows[idx])
            col = int(cols[idx])
            radius_px = float(dt[row, col])
            thickness_um = 2.0 * radius_px * pixel_size_um
            if max_value_um is not None and thickness_um > float(max_value_um):
                continue
            cv2.circle(
                value_map,
                (col, row),
                max(1, int(np.ceil(radius_px))),
                float(thickness_um),
                thickness=-1,
            )
    painted = np.full(mask.shape, np.nan, dtype=np.float32)
    keep = (mask > 0) & (value_map > 0)
    painted[keep] = value_map[keep]
    return painted


def _radius_samples(
    mask: np.ndarray,
    pixel_size_um: float,
    bbox_um: tuple[float, float, float, float],
    *,
    source: str,
    smooth_um: float,
) -> list[FabRuleSample]:
    sigma_px = max(smooth_um / pixel_size_um, 0.8)
    min_len = max(24, int(math.ceil(4.0 * sigma_px)))
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    samples: list[FabRuleSample] = []
    straight_px = _RADIUS_STRAIGHT_UM / pixel_size_um
    for contour in contours:
        pts = contour[:, 0, :].astype(np.float64)
        if pts.shape[0] < min_len:
            continue
        xs = gaussian_filter1d(pts[:, 0], sigma_px, mode="wrap")
        ys = gaussian_filter1d(pts[:, 1], sigma_px, mode="wrap")
        dx = np.gradient(xs)
        dy = np.gradient(ys)
        ddx = np.gradient(dx)
        ddy = np.gradient(dy)
        speed2 = dx * dx + dy * dy
        kappa = np.abs(dx * ddy - dy * ddx) / np.maximum(speed2, 1e-9) ** 1.5
        radius_px = 1.0 / np.maximum(kappa, 1e-9)
        for idx in range(radius_px.size):
            radius = float(radius_px[idx])
            if radius >= straight_px:
                continue
            if radius > float(radius_px[idx - 1]) or radius > float(
                radius_px[(idx + 1) % radius_px.size]
            ):
                continue
            x_um, y_um = _px_to_um(float(pts[idx, 0]), float(pts[idx, 1]), pixel_size_um, bbox_um)
            samples.append(
                FabRuleSample(
                    source=source,
                    kind="radius",
                    x_um=x_um,
                    y_um=y_um,
                    value_um=radius * pixel_size_um,
                )
            )
    return samples


def measure_fab_rules_on_mask(
    mask: np.ndarray,
    pixel_size_um: float,
    bbox_um: tuple[float, float, float, float],
    *,
    source: str,
    radius_smooth_um: float = _RADIUS_SMOOTH_UM,
) -> FabRuleSide:
    """Measure min thickness, gap, radius, and area on one binary mask."""
    binary = _drop_small_components(_as_binary(mask), _MIN_COMPONENT_AREA_PX)
    thickness_map, thickness_samples = _disk_samples(
        binary,
        pixel_size_um,
        bbox_um,
        source=source,
        kind="thickness",
    )
    void = (1 - binary).astype(np.uint8)
    gap_map, gap_samples = _disk_samples(
        void,
        pixel_size_um,
        bbox_um,
        source=source,
        kind="gap",
        exclude_border_px=_BORDER_GAP_PX,
        max_value_um=_MAX_GAP_UM,
    )
    radius_samples = _radius_samples(
        binary,
        pixel_size_um,
        bbox_um,
        source=source,
        smooth_um=radius_smooth_um,
    )
    thickness_vals = np.asarray([s.value_um for s in thickness_samples], dtype=np.float64)
    gap_vals = np.asarray([s.value_um for s in gap_samples], dtype=np.float64)
    radius_vals = np.asarray([s.value_um for s in radius_samples], dtype=np.float64)
    solid_areas = _component_areas_um2(binary, pixel_size_um, holes=False)
    hole_areas = _component_areas_um2(binary, pixel_size_um, holes=True)
    return FabRuleSide(
        min_thickness_um=_finite_min(thickness_vals),
        p5_thickness_um=_finite_percentile(thickness_vals, 5.0),
        min_gap_um=_finite_min(gap_vals),
        p5_gap_um=_finite_percentile(gap_vals, 5.0),
        min_radius_um=_finite_percentile(radius_vals, 5.0),
        min_radius_abs_um=_finite_min(radius_vals),
        min_area_um2=_finite_min(solid_areas),
        min_hole_area_um2=_finite_min(hole_areas),
        thickness_map_um=thickness_map,
        gap_map_um=gap_map,
        samples=[*thickness_samples, *gap_samples, *radius_samples],
    )


def _crop_exclusion(
    mask: np.ndarray,
    exclusion_mask: np.ndarray | None,
) -> np.ndarray:
    out = _as_binary(mask)
    if exclusion_mask is None:
        return out
    if out.shape != exclusion_mask.shape:
        raise ValueError("exclusion_mask shape must match mask")
    out = out.copy()
    out[exclusion_mask > 0] = 0
    return out


def measure_fab_rules(
    design_mask: np.ndarray,
    pixel_size_um: float,
    bbox_um: tuple[float, float, float, float],
    printed_mask: np.ndarray | None = None,
    radius_smooth_um: float = _RADIUS_SMOOTH_UM,
    exclusion_mask: np.ndarray | None = None,
) -> FabRuleResult:
    """Measure fab rules on the design and, when available, the printed mask.

    Fiducial pixels in ``exclusion_mask`` are omitted from the collective
    design and print measurements.
    """
    design = measure_fab_rules_on_mask(
        _crop_exclusion(design_mask, exclusion_mask),
        pixel_size_um,
        bbox_um,
        source="design",
        radius_smooth_um=radius_smooth_um,
    )
    printed = None
    if printed_mask is not None:
        printed_bin = _as_binary(printed_mask)
        if printed_bin.shape != _as_binary(design_mask).shape:
            printed_bin = None
        if printed_bin is not None:
            printed = measure_fab_rules_on_mask(
                _crop_exclusion(printed_bin, exclusion_mask),
                pixel_size_um,
                bbox_um,
                source="print",
                radius_smooth_um=radius_smooth_um,
            )
    return FabRuleResult(
        design=design,
        printed=printed,
        pixel_size_um=float(pixel_size_um),
        radius_smooth_um=float(radius_smooth_um),
    )


def _fmt(value: float) -> str:
    return "nan" if not math.isfinite(value) else f"{value:.6f}"


def _write_map(
    path: Path, values: np.ndarray, bbox_um: tuple[float, float, float, float], title: str
) -> None:
    xmin, ymin, xmax, ymax = bbox_um
    fig, ax = plt.subplots(figsize=(6, 5))
    finite = values[np.isfinite(values)]
    vmin = float(np.percentile(finite, 2.0)) if finite.size else 0.0
    vmax = float(np.percentile(finite, 98.0)) if finite.size else 1.0
    if vmax <= vmin:
        vmax = vmin + 1e-6
    cmap = plt.colormaps["viridis"].copy()
    cmap.set_bad("#f4f4f4")
    image = ax.imshow(
        values,
        origin="upper",
        extent=[xmin, xmax, ymin, ymax],
        aspect="equal",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title(title)
    ax.set_xlabel("X (um)")
    ax.set_ylabel("Y (um)")
    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label("um")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _write_hist(
    path: Path,
    design_vals: np.ndarray,
    print_vals: np.ndarray | None,
    title: str,
    xlabel: str,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    if design_vals.size:
        ax.hist(design_vals, bins=40, alpha=0.65, label="design", color="#1f4e79")
    if print_vals is not None and print_vals.size:
        ax.hist(print_vals, bins=40, alpha=0.55, label="print", color="#c47b2b")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _kind_values(side: FabRuleSide, kind: str) -> np.ndarray:
    return np.asarray([s.value_um for s in side.samples if s.kind == kind], dtype=np.float64)


def measure_fiducial_controls(
    design_mask: np.ndarray,
    printed_mask: np.ndarray | None,
    boxes_px: list[tuple[int, int, int, int]],
    ids: list[str],
    pixel_size_um: float,
) -> list[dict[str, float | str]]:
    """Measure each fiducial crop as a control, separate from device stats."""
    rows: list[dict[str, float | str]] = []
    design = _as_binary(design_mask)
    printed = None if printed_mask is None else _as_binary(printed_mask)
    for fid, (x, y, w, h) in zip(ids, boxes_px, strict=False):
        design_crop = design[y : y + h, x : x + w]
        side = measure_fab_rules_on_mask(
            design_crop,
            pixel_size_um,
            (0.0, 0.0, w * pixel_size_um, h * pixel_size_um),
            source=f"fiducial_{fid}",
        )
        row: dict[str, float | str] = {
            "id": fid,
            "design_min_thickness_um": side.min_thickness_um,
            "design_median_thickness_um": (
                float(np.median([s.value_um for s in side.samples if s.kind == "thickness"]))
                if any(s.kind == "thickness" for s in side.samples)
                else float("nan")
            ),
        }
        if printed is not None and printed.shape == design.shape:
            print_crop = printed[y : y + h, x : x + w]
            print_side = measure_fab_rules_on_mask(
                print_crop,
                pixel_size_um,
                (0.0, 0.0, w * pixel_size_um, h * pixel_size_um),
                source=f"fiducial_{fid}_print",
            )
            inter = float(np.logical_and(design_crop > 0, print_crop > 0).sum())
            union = float(np.logical_or(design_crop > 0, print_crop > 0).sum())
            row["print_min_thickness_um"] = print_side.min_thickness_um
            row["iou"] = inter / union if union > 0 else float("nan")
        rows.append(row)
    return rows


def write_fiducial_controls_csv(path: str | Path, rows: list[dict[str, float | str]]) -> Path:
    """Write per-fiducial control measurements."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "design_min_thickness_um",
        "design_median_thickness_um",
        "print_min_thickness_um",
        "iou",
    ]
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "nan") for key in fieldnames})
    return out


def write_fab_rule_outputs(
    result: FabRuleResult,
    out_dir: str | Path,
    bbox_um: tuple[float, float, float, float],
) -> dict[str, Path]:
    """Write fab-rule CSVs, maps, and histograms."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    summary_path = out / "fab_rules_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric_name", "value"])
        for name, value in result.summary_rows():
            writer.writerow([name, _fmt(float(value))])
    write_metrics_metadata(
        summary_path,
        metric_scope="global",
        extra={
            "radius_smooth_um": result.radius_smooth_um,
            "pixel_size_um": result.pixel_size_um,
            "notes": (
                "Thickness and gap are inscribed-disk diameters at distance-transform peaks. "
                "min_radius_um is the 5th percentile of local curvature radii after contour smoothing."
            ),
        },
    )
    paths["summary"] = summary_path

    samples_path = out / "fab_rules_samples.csv"
    with samples_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "kind", "x_um", "y_um", "value_um"])
        sides = [result.design] + ([result.printed] if result.printed is not None else [])
        for side in sides:
            for sample in side.samples:
                writer.writerow(
                    [
                        sample.source,
                        sample.kind,
                        _fmt(sample.x_um),
                        _fmt(sample.y_um),
                        _fmt(sample.value_um),
                    ]
                )
    paths["samples"] = samples_path

    if result.design.thickness_map_um is not None:
        path = out / "design_thickness_map.png"
        _write_map(path, result.design.thickness_map_um, bbox_um, "Design local thickness")
        paths["design_thickness_map"] = path
    if result.design.gap_map_um is not None:
        path = out / "design_gap_map.png"
        _write_map(path, result.design.gap_map_um, bbox_um, "Design local gap")
        paths["design_gap_map"] = path
    if result.printed is not None and result.printed.thickness_map_um is not None:
        path = out / "print_thickness_map.png"
        _write_map(path, result.printed.thickness_map_um, bbox_um, "Print local thickness")
        paths["print_thickness_map"] = path
    if result.printed is not None and result.printed.gap_map_um is not None:
        path = out / "print_gap_map.png"
        _write_map(path, result.printed.gap_map_um, bbox_um, "Print local gap")
        paths["print_gap_map"] = path

    hist_specs = (
        ("thickness", "Local thickness", "thickness (um)", "thickness_hist.png"),
        ("gap", "Local gap", "gap (um)", "gap_hist.png"),
        ("radius", "Local radius of curvature", "radius (um)", "radius_hist.png"),
    )
    for kind, title, xlabel, filename in hist_specs:
        path = out / filename
        _write_hist(
            path,
            _kind_values(result.design, kind),
            None if result.printed is None else _kind_values(result.printed, kind),
            title,
            xlabel,
        )
        paths[filename.replace(".png", "")] = path
    return paths
