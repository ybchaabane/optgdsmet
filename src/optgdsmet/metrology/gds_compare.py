"""GDS-vs-GDS geometry comparison and bias sweep utilities."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import gdstk
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union

from optgdsmet.gds.layout import read_gds_polygons


@dataclass(frozen=True)
class GdsCompareResult:
    """Summary outputs from design-vs-printed GDS comparison."""

    xor_area_um2: float
    xor_area_fraction: float
    best_fit_bias_um: float
    best_fit_xor_area_um2: float
    sweep_bias_um: np.ndarray
    sweep_xor_area_um2: np.ndarray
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


def _sweep_biases(start_um: float, stop_um: float, step_um: float) -> np.ndarray:
    if step_um <= 0:
        raise ValueError("bias_step_um must be positive")
    n = int(np.floor((stop_um - start_um) / step_um)) + 1
    if n <= 0:
        raise ValueError("Invalid bias sweep range")
    return start_um + step_um * np.arange(n, dtype=np.float64)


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


def compare_gds_files(
    gds_a: str | Path,
    gds_b: str | Path,
    out_dir: str | Path,
    cell_name_a: str | None = None,
    cell_name_b: str | None = None,
    layers_a: list[int] | None = None,
    layers_b: list[int] | None = None,
    bias_min_um: float = -1.0,
    bias_max_um: float = 1.0,
    bias_step_um: float = 0.02,
    xor_layer: int = 201,
    local_bias_tile_um: float | None = None,
) -> GdsCompareResult:
    """Compute XOR metrics and best-fit global bias between two GDS files."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    polys_a = read_gds_polygons(gds_a, cell_name=cell_name_a, layers=layers_a)
    polys_b = read_gds_polygons(gds_b, cell_name=cell_name_b, layers=layers_b)

    geom_a = _polygons_to_shapely(polys_a)
    geom_b = _polygons_to_shapely(polys_b)

    xor_geom = geom_a.symmetric_difference(geom_b)
    union_geom = geom_a.union(geom_b)

    xor_area = _geometry_area(xor_geom)
    union_area = _geometry_area(union_geom)
    xor_fraction = _safe_fraction(xor_area, union_area)

    sweep_bias = _sweep_biases(bias_min_um, bias_max_um, bias_step_um)
    sweep_xor_area = np.zeros_like(sweep_bias)

    for i, bias in enumerate(sweep_bias):
        biased_design = _buffer_geometry(geom_a, float(bias))
        xor_b = biased_design.symmetric_difference(geom_b)
        sweep_xor_area[i] = _geometry_area(xor_b)

    best_idx = int(np.argmin(sweep_xor_area))
    best_bias = float(sweep_bias[best_idx])
    best_xor_area = float(sweep_xor_area[best_idx])

    metrics_csv = out_path / "metrics.csv"
    with metrics_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value", "unit"])
        writer.writerow(["xor_area", f"{xor_area:.10f}", "um^2"])
        writer.writerow(["xor_area_fraction", f"{xor_fraction:.10f}", ""])
        writer.writerow(["best_fit_bias", f"{best_bias:.10f}", "um"])
        writer.writerow(["best_fit_xor_area", f"{best_xor_area:.10f}", "um^2"])
        writer.writerow(["bias_sweep_min", f"{bias_min_um:.10f}", "um"])
        writer.writerow(["bias_sweep_max", f"{bias_max_um:.10f}", "um"])
        writer.writerow(["bias_sweep_step", f"{bias_step_um:.10f}", "um"])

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

                tile_xor = np.array(
                    [
                        _geometry_area(_buffer_geometry(ga, float(b)).symmetric_difference(gb))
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
            writer.writerow(["x_center_um", "y_center_um", "best_bias_um", "best_xor_area_um2", "tile_x0_um", "tile_y0_um"])
            for row in rows:
                writer.writerow([f"{row[0]:.6f}", f"{row[1]:.6f}", f"{row[2]:.6f}", f"{row[3]:.6f}", f"{row[4]:.6f}", f"{row[5]:.6f}"])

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
        best_fit_bias_um=best_bias,
        best_fit_xor_area_um2=best_xor_area,
        sweep_bias_um=sweep_bias,
        sweep_xor_area_um2=sweep_xor_area,
        local_bias_csv=local_csv,
        local_bias_plot=local_plot,
    )
