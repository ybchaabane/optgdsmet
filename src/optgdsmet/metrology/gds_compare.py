"""GDS-vs-GDS geometry comparison and bias sweep utilities."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import gdstk
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

from optgdsmet.gds.layout import read_gds_polygons
from optgdsmet.gds.rasterize import rasterize_polygons
from optgdsmet.io.metadata import write_metrics_metadata


@dataclass(frozen=True)
class GdsCompareResult:
    """Summary outputs from design-vs-printed GDS comparison."""

    xor_area_um2: float
    xor_area_fraction: float
    intersection_area_um2: float
    union_area_um2: float
    iou: float
    dice: float
    best_fit_bias_um: float
    best_fit_xor_area_um2: float
    sweep_bias_um: np.ndarray
    sweep_xor_area_um2: np.ndarray
    metrics_csv: Path
    compare_metrics_csv: Path
    bias_sweep_csv: Path
    corner_tip_metrics_csv: Path | None
    corner_tip_debug_plot: Path | None
    corner_rounding_proxy_mean_um: float
    defect_report_csv: Path | None
    defect_debug_plot: Path | None
    local_bias_csv: Path | None
    local_bias_plot: Path | None


def _polygons_to_shapely(polygons: list[np.ndarray]) -> MultiPolygon | Polygon:
    shapes: list[Polygon] = []
    for points in polygons:
        if points.shape[0] < 3:
            continue
        poly = Polygon(points)
        if poly.is_empty:
            continue
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            continue
        if isinstance(poly, Polygon):
            shapes.append(poly)
        elif isinstance(poly, MultiPolygon):
            shapes.extend(list(poly.geoms))

    if not shapes:
        return Polygon()

    merged = unary_union(shapes)
    if isinstance(merged, (Polygon, MultiPolygon)):
        return merged
    if merged.geom_type == "GeometryCollection":
        polys = [g for g in merged.geoms if isinstance(g, Polygon)]
        return unary_union(polys) if polys else Polygon()
    return Polygon()


def _geometry_area(geom: Polygon | MultiPolygon) -> float:
    return float(geom.area) if not geom.is_empty else 0.0


def _safe_fraction(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return float(numerator / denominator)


def _sweep_biases(
    start_um: float, stop_um: float, step_um: float, max_steps: int | None = None
) -> np.ndarray:
    if step_um <= 0:
        raise ValueError("bias_step_um must be positive")
    n = int(np.floor((stop_um - start_um) / step_um)) + 1
    if n <= 0:
        raise ValueError("Invalid bias sweep range")
    if max_steps is not None and n > max_steps:
        # Coarsen so we don't exceed the step cap; always include both endpoints
        biases = np.linspace(start_um, stop_um, max_steps, dtype=np.float64)
        return biases
    return start_um + step_um * np.arange(n, dtype=np.float64)


def _compare_raster_pitch_um(
    bounds: tuple[float, float, float, float],
    *,
    max_side_px: int = 2048,
    min_pitch_um: float = 0.005,
) -> float:
    """Choose a compare raster pitch that keeps the longest side bounded."""
    minx, miny, maxx, maxy = bounds
    span = max(float(maxx - minx), float(maxy - miny), float(min_pitch_um))
    return max(float(min_pitch_um), span / float(max_side_px))


def _rasterize_compare_mask(
    polygons: list[np.ndarray],
    bbox_um: tuple[float, float, float, float],
    pixel_size_um: float,
) -> np.ndarray:
    if not polygons:
        xmin, ymin, xmax, ymax = bbox_um
        width = max(1, int(np.ceil((xmax - xmin) / pixel_size_um)))
        height = max(1, int(np.ceil((ymax - ymin) / pixel_size_um)))
        return np.zeros((height, width), dtype=np.uint8)
    return rasterize_polygons(polygons, pixel_size_um=pixel_size_um, bbox_um=bbox_um).mask


def _bias_mask(mask: np.ndarray, bias_um: float, pixel_size_um: float) -> np.ndarray:
    """Apply an isotropic morphological bias to a binary mask."""
    radius_px = int(round(abs(float(bias_um)) / float(pixel_size_um)))
    if radius_px <= 0:
        return mask
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius_px + 1, 2 * radius_px + 1)
    )
    if bias_um > 0:
        return cv2.dilate(mask, kernel)
    return cv2.erode(mask, kernel)


def _raster_xor_area_um2(
    design_mask: np.ndarray,
    printed_mask: np.ndarray,
    bias_um: float,
    pixel_size_um: float,
) -> float:
    biased = _bias_mask(design_mask, bias_um, pixel_size_um)
    xor = np.logical_xor(biased > 0, printed_mask > 0)
    return float(np.count_nonzero(xor)) * float(pixel_size_um) * float(pixel_size_um)


def _buffer_geometry(geom: Polygon | MultiPolygon, bias_um: float) -> Polygon | MultiPolygon:
    if geom.is_empty:
        return geom
    buffered = geom.buffer(float(bias_um), join_style=2)
    if buffered.is_empty:
        return Polygon()
    if isinstance(buffered, (Polygon, MultiPolygon)):
        return buffered
    polys = [g for g in getattr(buffered, "geoms", []) if isinstance(g, Polygon)]
    return unary_union(polys) if polys else Polygon()


def _iter_polygon_coords(geom: Polygon | MultiPolygon) -> list[np.ndarray]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [np.asarray(geom.exterior.coords[:-1], dtype=np.float64)]
    if isinstance(geom, MultiPolygon):
        return [
            np.asarray(poly.exterior.coords[:-1], dtype=np.float64)
            for poly in geom.geoms
            if not poly.is_empty
        ]
    return []


def _iter_polygons(geom: Polygon | MultiPolygon) -> list[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return [poly for poly in geom.geoms if not poly.is_empty]
    return []


def _iter_points_from_geometry(geom: Polygon | MultiPolygon | LineString) -> np.ndarray:
    """Collect representative XY points from a shapely geometry for projections."""
    if geom.is_empty:
        return np.zeros((0, 2), dtype=np.float64)
    if isinstance(geom, Polygon):
        return np.asarray(geom.exterior.coords[:-1], dtype=np.float64)
    if isinstance(geom, MultiPolygon):
        pts = [
            np.asarray(poly.exterior.coords[:-1], dtype=np.float64)
            for poly in geom.geoms
            if not poly.is_empty
        ]
        return np.vstack(pts) if pts else np.zeros((0, 2), dtype=np.float64)
    if isinstance(geom, LineString):
        return np.asarray(geom.coords, dtype=np.float64)
    if hasattr(geom, "geoms"):
        pts = [_iter_points_from_geometry(part) for part in geom.geoms]
        pts = [p for p in pts if p.size > 0]
        return np.vstack(pts) if pts else np.zeros((0, 2), dtype=np.float64)
    return np.zeros((0, 2), dtype=np.float64)


def _compute_corner_tip_metrics(
    geom_design: Polygon | MultiPolygon,
    geom_printed: Polygon | MultiPolygon,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, float]], dict[str, float]]:
    """Compute corner retreat and line-end shortening proxies."""
    corner_rows: list[tuple[float, float, float]] = []
    line_end_rows: list[tuple[int, float]] = []
    printed_boundary = geom_printed.boundary

    design_polys = _iter_polygon_coords(geom_design)
    for poly_idx, poly in enumerate(design_polys):
        if poly.shape[0] < 4:
            continue

        # Corner retreat proxy at near-right-angle corners.
        n = poly.shape[0]
        for i in range(n):
            p_prev = poly[(i - 1) % n]
            p_cur = poly[i]
            p_next = poly[(i + 1) % n]
            v1 = p_prev - p_cur
            v2 = p_next - p_cur
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            if n1 < 1e-9 or n2 < 1e-9:
                continue
            cosang = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
            angle = float(np.degrees(np.arccos(cosang)))
            if angle < 45.0 or angle > 135.0:
                continue
            point = Point(float(p_cur[0]), float(p_cur[1]))
            dist = float(printed_boundary.distance(point))
            # Positive means corner is outside printed geometry (retreated/rounded-in).
            signed_retreat = dist if not geom_printed.covers(point) else -dist
            corner_rows.append((float(p_cur[0]), float(p_cur[1]), signed_retreat))

        # Line-end shortening proxy for rectangle-like features.
        rect = cv2.minAreaRect(poly.astype(np.float32))
        center = np.asarray(rect[0], dtype=np.float64)
        w, h = float(rect[1][0]), float(rect[1][1])
        if w <= 0 or h <= 0:
            continue
        length = max(w, h)
        width = min(w, h)
        if length < max(1.0, 1.5 * width):
            continue
        box_pts = cv2.boxPoints(rect).astype(np.float64)
        edges = [box_pts[(i + 1) % 4] - box_pts[i] for i in range(4)]
        lengths = [float(np.linalg.norm(e)) for e in edges]
        axis_i = int(np.argmax(lengths))
        tangent = edges[axis_i] / (lengths[axis_i] + 1e-12)
        p0 = center - 0.5 * length * tangent
        p1 = center + 0.5 * length * tangent
        probe_strip = LineString(
            [(float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))]
        ).buffer(max(0.2, 0.7 * width), cap_style=2, join_style=2)
        overlap = geom_printed.intersection(probe_strip)
        pts = _iter_points_from_geometry(overlap)
        if pts.shape[0] < 2:
            continue
        t = (pts - center[None, :]) @ tangent
        measured_length = float(np.max(t) - np.min(t))
        shortening = max(0.0, float(length - measured_length))
        line_end_rows.append((poly_idx, shortening))

    corner_vals = np.asarray([row[2] for row in corner_rows], dtype=np.float64)
    corner_pos = corner_vals[corner_vals > 0.0]
    shorten_vals = np.asarray([row[1] for row in line_end_rows], dtype=np.float64)

    summary = {
        "corner_rounding_proxy_mean_um": float(np.mean(corner_pos)) if corner_pos.size > 0 else 0.0,
        "corner_retreat_p95_um": float(np.quantile(corner_pos, 0.95))
        if corner_pos.size > 0
        else 0.0,
        "line_end_shortening_mean_um": float(np.mean(shorten_vals))
        if shorten_vals.size > 0
        else 0.0,
        "line_end_shortening_p95_um": float(np.quantile(shorten_vals, 0.95))
        if shorten_vals.size > 0
        else 0.0,
        "num_corner_samples": float(corner_rows.__len__()),
        "num_line_end_samples": float(line_end_rows.__len__()),
    }
    return corner_rows, line_end_rows, summary


def _write_corner_tip_outputs(
    out_dir: Path,
    geom_design: Polygon | MultiPolygon,
    geom_printed: Polygon | MultiPolygon,
) -> tuple[Path | None, Path | None, float]:
    if geom_design.is_empty or geom_printed.is_empty:
        return None, None, float("nan")
    corner_rows, line_end_rows, summary = _compute_corner_tip_metrics(geom_design, geom_printed)

    csv_path = out_dir / "corner_tip_metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["section", "id", "x_um", "y_um", "value_um", "note"])
        for key in (
            "corner_rounding_proxy_mean_um",
            "corner_retreat_p95_um",
            "line_end_shortening_mean_um",
            "line_end_shortening_p95_um",
        ):
            writer.writerow(["summary", key, "", "", f"{summary[key]:.10f}", ""])
        writer.writerow(
            ["summary", "num_corner_samples", "", "", f"{summary['num_corner_samples']:.0f}", ""]
        )
        writer.writerow(
            [
                "summary",
                "num_line_end_samples",
                "",
                "",
                f"{summary['num_line_end_samples']:.0f}",
                "",
            ]
        )
        for i, (x_um, y_um, retreat_um) in enumerate(corner_rows):
            writer.writerow(
                [
                    "corner",
                    f"corner_{i}",
                    f"{x_um:.6f}",
                    f"{y_um:.6f}",
                    f"{retreat_um:.10f}",
                    "signed_retreat",
                ]
            )
        for i, (poly_idx, shortening_um) in enumerate(line_end_rows):
            writer.writerow(
                [
                    "line_end",
                    f"line_end_{i}",
                    "",
                    "",
                    f"{shortening_um:.10f}",
                    f"feature_index={poly_idx}",
                ]
            )
    write_metrics_metadata(csv_path, metric_scope="per_feature")

    plot_path = out_dir / "corner_tip_debug.png"
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 5))

    for poly in _iter_polygon_coords(geom_design):
        ax0.plot(poly[:, 0], poly[:, 1], color="gold", linewidth=1.0, alpha=0.9)
    for poly in _iter_polygon_coords(geom_printed):
        ax0.plot(poly[:, 0], poly[:, 1], color="cyan", linewidth=0.8, alpha=0.55)
    if corner_rows:
        pts = np.asarray([[r[0], r[1]] for r in corner_rows], dtype=np.float64)
        vals = np.asarray([r[2] for r in corner_rows], dtype=np.float64)
        vlim = max(0.2, float(np.quantile(np.abs(vals), 0.95)))
        sc = ax0.scatter(pts[:, 0], pts[:, 1], c=vals, cmap="coolwarm", vmin=-vlim, vmax=vlim, s=16)
        cbar = fig.colorbar(sc, ax=ax0)
        cbar.set_label("Corner signed retreat (um)")
    ax0.set_title("Design/Printed + Corner Retreat")
    ax0.set_aspect("equal")
    ax0.grid(True, alpha=0.2)

    if line_end_rows:
        xx = np.arange(len(line_end_rows))
        yy = np.asarray([row[1] for row in line_end_rows], dtype=np.float64)
        ax1.bar(xx, yy, color="tab:orange")
        ax1.set_xlabel("Sample index")
        ax1.set_ylabel("Shortening (um)")
    ax1.set_title("Line-End Shortening Proxy")
    ax1.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return csv_path, plot_path, float(summary["corner_rounding_proxy_mean_um"])


def _write_defect_outputs(
    out_dir: Path,
    geom_design: Polygon | MultiPolygon,
    geom_printed: Polygon | MultiPolygon,
) -> tuple[Path | None, Path | None]:
    if geom_design.is_empty and geom_printed.is_empty:
        return None, None

    opens_geom = geom_design.difference(geom_printed)
    bridges_geom = geom_printed.difference(geom_design)

    open_polys = _iter_polygons(opens_geom)
    bridge_polys = _iter_polygons(bridges_geom)

    csv_path = out_dir / "defect_report.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "defect_id",
                "defect_type",
                "area_um2",
                "centroid_x_um",
                "centroid_y_um",
                "bbox_xmin_um",
                "bbox_ymin_um",
                "bbox_xmax_um",
                "bbox_ymax_um",
            ]
        )
        idx = 0
        for defect_type, polys in (("open", open_polys), ("bridge", bridge_polys)):
            for poly in polys:
                area = float(poly.area)
                if area <= 0:
                    continue
                c = poly.centroid
                minx, miny, maxx, maxy = poly.bounds
                writer.writerow(
                    [
                        f"{defect_type}_{idx}",
                        defect_type,
                        f"{area:.10f}",
                        f"{float(c.x):.6f}",
                        f"{float(c.y):.6f}",
                        f"{float(minx):.6f}",
                        f"{float(miny):.6f}",
                        f"{float(maxx):.6f}",
                        f"{float(maxy):.6f}",
                    ]
                )
                idx += 1
    write_metrics_metadata(csv_path, metric_scope="per_feature")

    plot_path = out_dir / "defect_debug.png"
    fig, ax = plt.subplots(figsize=(7, 6))
    for poly in _iter_polygon_coords(geom_design):
        ax.plot(poly[:, 0], poly[:, 1], color="gold", linewidth=0.9, alpha=0.9)
    for poly in _iter_polygon_coords(geom_printed):
        ax.plot(poly[:, 0], poly[:, 1], color="cyan", linewidth=0.8, alpha=0.6)
    for poly in _iter_polygon_coords(opens_geom):
        ax.fill(poly[:, 0], poly[:, 1], color="red", alpha=0.30)
    for poly in _iter_polygon_coords(bridges_geom):
        ax.fill(poly[:, 0], poly[:, 1], color="lime", alpha=0.25)
    ax.set_title("Defect Overlay (red=open, green=bridge)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return csv_path, plot_path


def compare_gds_files(
    gds_a: str | Path,
    gds_b: str | Path,
    out_dir: str | Path,
    cell_name_a: str | None = None,
    cell_name_b: str | None = None,
    layers_a: list[int] | None = None,
    layers_b: list[int] | None = None,
    bias_min_um: float = -0.5,
    bias_max_um: float = 0.5,
    bias_step_um: float = 0.05,
    xor_layer: int = 201,
    local_bias_tile_um: float | None = None,
    max_sweep_steps: int = 21,
    sweep_simplify_tolerance_um: float = 0.002,
) -> GdsCompareResult:
    """Compute XOR metrics and best-fit global bias between two GDS files."""
    del sweep_simplify_tolerance_um  # retained for call-site compatibility
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    polys_a = read_gds_polygons(gds_a, cell_name=cell_name_a, layers=layers_a)
    polys_b = read_gds_polygons(gds_b, cell_name=cell_name_b, layers=layers_b)

    geom_a = _polygons_to_shapely(polys_a)
    geom_b = _polygons_to_shapely(polys_b)

    xor_geom = geom_a.symmetric_difference(geom_b)
    intersection_geom = geom_a.intersection(geom_b)
    union_geom = geom_a.union(geom_b)

    xor_area = _geometry_area(xor_geom)
    intersection_area = _geometry_area(intersection_geom)
    union_area = _geometry_area(union_geom)
    xor_fraction = _safe_fraction(xor_area, union_area)
    iou = _safe_fraction(intersection_area, union_area)
    dice = _safe_fraction(2.0 * intersection_area, _geometry_area(geom_a) + _geometry_area(geom_b))

    sweep_bias = _sweep_biases(bias_min_um, bias_max_um, bias_step_um, max_steps=max_sweep_steps)
    sweep_xor_area = np.zeros_like(sweep_bias)

    union_bounds = union_geom.bounds if not union_geom.is_empty else geom_a.bounds
    pad_um = max(abs(float(bias_min_um)), abs(float(bias_max_um)), 0.0) + 0.05
    compare_bbox = (
        float(union_bounds[0] - pad_um),
        float(union_bounds[1] - pad_um),
        float(union_bounds[2] + pad_um),
        float(union_bounds[3] + pad_um),
    )
    compare_pitch_um = _compare_raster_pitch_um(compare_bbox)
    design_mask = _rasterize_compare_mask(polys_a, compare_bbox, compare_pitch_um)
    printed_mask = _rasterize_compare_mask(polys_b, compare_bbox, compare_pitch_um)
    for i, bias in enumerate(sweep_bias):
        sweep_xor_area[i] = _raster_xor_area_um2(
            design_mask, printed_mask, float(bias), compare_pitch_um
        )

    best_idx = int(np.argmin(sweep_xor_area))
    best_bias = float(sweep_bias[best_idx])
    best_xor_area = float(sweep_xor_area[best_idx])

    metrics_csv = out_path / "metrics.csv"
    with metrics_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value", "unit"])
        writer.writerow(["xor_area", f"{xor_area:.10f}", "um^2"])
        writer.writerow(["xor_area_fraction", f"{xor_fraction:.10f}", ""])
        writer.writerow(["intersection_area", f"{intersection_area:.10f}", "um^2"])
        writer.writerow(["union_area", f"{union_area:.10f}", "um^2"])
        writer.writerow(["iou", f"{iou:.10f}", ""])
        writer.writerow(["dice", f"{dice:.10f}", ""])
        writer.writerow(["best_fit_bias", f"{best_bias:.10f}", "um"])
        writer.writerow(["best_fit_xor_area", f"{best_xor_area:.10f}", "um^2"])
        writer.writerow(["bias_sweep_min", f"{bias_min_um:.10f}", "um"])
        writer.writerow(["bias_sweep_max", f"{bias_max_um:.10f}", "um"])
        writer.writerow(["bias_sweep_step", f"{bias_step_um:.10f}", "um"])
    write_metrics_metadata(metrics_csv, metric_scope="global")

    compare_metrics_csv = out_path / "compare_metrics.csv"
    with compare_metrics_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value", "unit"])
        writer.writerow(["xor_area", f"{xor_area:.10f}", "um^2"])
        writer.writerow(["xor_area_fraction", f"{xor_fraction:.10f}", ""])
        writer.writerow(["intersection_area", f"{intersection_area:.10f}", "um^2"])
        writer.writerow(["union_area", f"{union_area:.10f}", "um^2"])
        writer.writerow(["iou", f"{iou:.10f}", ""])
        writer.writerow(["dice", f"{dice:.10f}", ""])
        writer.writerow(["best_fit_bias", f"{best_bias:.10f}", "um"])
        writer.writerow(["best_fit_xor_area", f"{best_xor_area:.10f}", "um^2"])
    write_metrics_metadata(compare_metrics_csv, metric_scope="global")

    bias_sweep_csv = out_path / "bias_sweep.csv"
    with bias_sweep_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["bias_um", "xor_area_um2"])
        for bias, xor_val in zip(sweep_bias, sweep_xor_area, strict=True):
            writer.writerow([f"{float(bias):.10f}", f"{float(xor_val):.10f}"])
    write_metrics_metadata(bias_sweep_csv, metric_scope="global")

    xor_polys = gdstk.boolean(polys_a, polys_b, "xor", layer=int(xor_layer), datatype=0)
    xor_gds = out_path / "xor_result.gds"
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell("XOR")
    if xor_polys is not None:
        for poly in xor_polys:
            cell.add(poly)
    lib.write_gds(xor_gds)

    plot_path = out_path / "xor_vs_bias.png"
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sweep_bias, sweep_xor_area, color="tab:blue", linewidth=1.8)
    ax.scatter([best_bias], [best_xor_area], color="tab:red", zorder=3)
    ax.set_xlabel("Global bias (um)")
    ax.set_ylabel("XOR area (um^2)")
    ax.set_title("XOR Area vs Global Bias")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    local_csv: Path | None = None
    local_plot: Path | None = None
    corner_tip_csv, corner_tip_plot, corner_rounding_proxy_mean_um = _write_corner_tip_outputs(
        out_path, geom_design=geom_a, geom_printed=geom_b
    )
    defect_csv, defect_plot = _write_defect_outputs(
        out_path, geom_design=geom_a, geom_printed=geom_b
    )
    if local_bias_tile_um is not None and local_bias_tile_um > 0:
        minx, miny, maxx, maxy = union_geom.bounds
        tx = float(local_bias_tile_um)
        ty = float(local_bias_tile_um)
        nx = max(1, int(np.ceil((maxx - minx) / tx)))
        ny = max(1, int(np.ceil((maxy - miny) / ty)))

        rows: list[tuple[float, float, float, float, float, float]] = []
        bias_map = np.full((ny, nx), np.nan, dtype=np.float64)

        for iy in range(ny):
            for ix in range(nx):
                x0 = minx + ix * tx
                y0 = miny + iy * ty
                tile = box(x0, y0, x0 + tx, y0 + ty)
                ga = geom_a.intersection(tile)
                gb = geom_b.intersection(tile)
                if ga.is_empty and gb.is_empty:
                    continue

                xmin, _, _, ymax = compare_bbox
                col0 = int(np.floor((x0 - xmin) / compare_pitch_um))
                col1 = int(np.ceil((x0 + tx - xmin) / compare_pitch_um))
                row0 = int(np.floor((ymax - (y0 + ty)) / compare_pitch_um))
                row1 = int(np.ceil((ymax - y0) / compare_pitch_um))
                col0 = max(0, col0)
                row0 = max(0, row0)
                col1 = min(design_mask.shape[1], max(col0 + 1, col1))
                row1 = min(design_mask.shape[0], max(row0 + 1, row1))
                tile_design = design_mask[row0:row1, col0:col1]
                tile_printed = printed_mask[row0:row1, col0:col1]
                tile_xor = np.array(
                    [
                        _raster_xor_area_um2(
                            tile_design, tile_printed, float(b), compare_pitch_um
                        )
                        for b in sweep_bias
                    ],
                    dtype=np.float64,
                )
                idx = int(np.argmin(tile_xor))
                bbest = float(sweep_bias[idx])
                xcenter = x0 + 0.5 * tx
                ycenter = y0 + 0.5 * ty
                bias_map[ny - 1 - iy, ix] = bbest
                rows.append((xcenter, ycenter, bbest, float(tile_xor[idx]), x0, y0))

        local_csv = out_path / "local_bias_map.csv"
        with local_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "x_center_um",
                    "y_center_um",
                    "best_bias_um",
                    "best_xor_area_um2",
                    "tile_x0_um",
                    "tile_y0_um",
                ]
            )
            for row in rows:
                writer.writerow(
                    [
                        f"{row[0]:.6f}",
                        f"{row[1]:.6f}",
                        f"{row[2]:.6f}",
                        f"{row[3]:.6f}",
                        f"{row[4]:.6f}",
                        f"{row[5]:.6f}",
                    ]
                )
        write_metrics_metadata(local_csv, metric_scope="per_tile")

        local_plot = out_path / "local_bias_map.png"
        fig2, ax2 = plt.subplots(figsize=(6, 5))
        im = ax2.imshow(
            bias_map,
            origin="upper",
            cmap="coolwarm",
            vmin=bias_min_um,
            vmax=bias_max_um,
            extent=[minx, maxx, miny, maxy],
            aspect="equal",
        )
        ax2.set_title("Local Best-Fit Bias Map (um)")
        ax2.set_xlabel("X (um)")
        ax2.set_ylabel("Y (um)")
        cbar = fig2.colorbar(im, ax=ax2)
        cbar.set_label("Bias (um)")
        fig2.tight_layout()
        fig2.savefig(local_plot, dpi=150)
        plt.close(fig2)

    return GdsCompareResult(
        xor_area_um2=float(xor_area),
        xor_area_fraction=float(xor_fraction),
        intersection_area_um2=float(intersection_area),
        union_area_um2=float(union_area),
        iou=float(iou),
        dice=float(dice),
        best_fit_bias_um=best_bias,
        best_fit_xor_area_um2=best_xor_area,
        sweep_bias_um=sweep_bias,
        sweep_xor_area_um2=sweep_xor_area,
        metrics_csv=metrics_csv,
        compare_metrics_csv=compare_metrics_csv,
        bias_sweep_csv=bias_sweep_csv,
        corner_tip_metrics_csv=corner_tip_csv,
        corner_tip_debug_plot=corner_tip_plot,
        corner_rounding_proxy_mean_um=float(corner_rounding_proxy_mean_um),
        defect_report_csv=defect_csv,
        defect_debug_plot=defect_plot,
        local_bias_csv=local_csv,
        local_bias_plot=local_plot,
    )
