"""Tile-based local uniformity map utilities."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from optgdsmet.io.metadata import write_metrics_metadata


@dataclass(frozen=True)
class LocalMapResult:
    """Outputs for one local map artifact pair."""

    csv_path: Path
    png_path: Path
    values: np.ndarray
    counts: np.ndarray


def _tile_grid_shape(
    bbox_um: tuple[float, float, float, float],
    tile_um: float,
) -> tuple[int, int]:
    xmin, ymin, xmax, ymax = bbox_um
    nx = max(1, int(np.ceil((xmax - xmin) / tile_um)))
    ny = max(1, int(np.ceil((ymax - ymin) / tile_um)))
    return nx, ny


def _render_heatmap(
    values: np.ndarray,
    bbox_um: tuple[float, float, float, float],
    out_png: Path,
    title: str,
    cbar_label: str,
    cmap: str = "coolwarm",
) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    xmin, ymin, xmax, ymax = bbox_um
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(
        values,
        origin="upper",
        extent=[xmin, xmax, ymin, ymax],
        aspect="equal",
        cmap=cmap,
    )
    ax.set_title(title)
    ax.set_xlabel("X (um)")
    ax.set_ylabel("Y (um)")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(cbar_label)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def write_local_map_from_points(
    points_um: np.ndarray,
    values: np.ndarray,
    bbox_um: tuple[float, float, float, float],
    tile_um: float,
    out_csv: str | Path,
    out_png: str | Path,
    metric_name: str,
    title: str,
) -> LocalMapResult:
    """Aggregate point samples to tile means and export CSV + heatmap."""
    if tile_um <= 0:
        raise ValueError("tile_um must be positive")
    points = np.asarray(points_um, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points_um must be Nx2")
    if points.shape[0] != vals.shape[0]:
        raise ValueError("points_um and values length mismatch")

    xmin, ymin, xmax, ymax = bbox_um
    nx, ny = _tile_grid_shape(bbox_um, tile_um)
    sums = np.zeros((ny, nx), dtype=np.float64)
    counts = np.zeros((ny, nx), dtype=np.int32)

    for (x_um, y_um), v in zip(points, vals, strict=True):
        if not (xmin <= x_um <= xmax and ymin <= y_um <= ymax):
            continue
        ix = min(nx - 1, max(0, int((x_um - xmin) / tile_um)))
        iy = min(ny - 1, max(0, int((y_um - ymin) / tile_um)))
        # image-like row index: top at row 0
        r = ny - 1 - iy
        sums[r, ix] += float(v)
        counts[r, ix] += 1

    values_map = np.full((ny, nx), np.nan, dtype=np.float64)
    valid = counts > 0
    values_map[valid] = sums[valid] / counts[valid]

    out_csv_path = Path(out_csv)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with out_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["tile_x0_um", "tile_y0_um", "tile_x1_um", "tile_y1_um", "count", metric_name])
        for row in range(ny):
            for col in range(nx):
                y0 = ymin + (ny - 1 - row) * tile_um
                x0 = xmin + col * tile_um
                x1 = min(xmax, x0 + tile_um)
                y1 = min(ymax, y0 + tile_um)
                metric_val = values_map[row, col]
                writer.writerow(
                    [
                        f"{x0:.6f}",
                        f"{y0:.6f}",
                        f"{x1:.6f}",
                        f"{y1:.6f}",
                        int(counts[row, col]),
                        "" if np.isnan(metric_val) else f"{metric_val:.10f}",
                    ]
                )
    write_metrics_metadata(
        out_csv_path,
        metric_scope="per_tile",
        extra={"metric_name": metric_name, "tile_um": float(tile_um)},
    )

    out_png_path = _render_heatmap(
        values=values_map,
        bbox_um=bbox_um,
        out_png=Path(out_png),
        title=title,
        cbar_label=metric_name,
    )
    return LocalMapResult(csv_path=out_csv_path, png_path=out_png_path, values=values_map, counts=counts)


def write_local_map_from_raster(
    raster_values: np.ndarray,
    valid_mask: np.ndarray,
    bbox_um: tuple[float, float, float, float],
    tile_um: float,
    out_csv: str | Path,
    out_png: str | Path,
    metric_name: str,
    title: str,
) -> LocalMapResult:
    """Aggregate raster values (with valid mask) to tile means and export CSV + heatmap."""
    values = np.asarray(raster_values, dtype=np.float64)
    mask = np.asarray(valid_mask)
    if values.ndim != 2 or mask.ndim != 2:
        raise ValueError("raster_values and valid_mask must be 2D")
    if values.shape != mask.shape:
        raise ValueError("raster_values and valid_mask shape mismatch")
    if tile_um <= 0:
        raise ValueError("tile_um must be positive")

    xmin, ymin, xmax, ymax = bbox_um
    ny_px, nx_px = values.shape
    px_um_x = (xmax - xmin) / max(1, nx_px)
    px_um_y = (ymax - ymin) / max(1, ny_px)
    # conservative pixel size for tile indexing.
    px_um = max(px_um_x, px_um_y)

    nx, ny = _tile_grid_shape(bbox_um, tile_um)
    sums = np.zeros((ny, nx), dtype=np.float64)
    counts = np.zeros((ny, nx), dtype=np.int32)

    yy, xx = np.where(mask > 0)
    for r_px, c_px in zip(yy, xx, strict=True):
        x_um = xmin + (float(c_px) + 0.5) * px_um
        y_um = ymax - (float(r_px) + 0.5) * px_um
        if not (xmin <= x_um <= xmax and ymin <= y_um <= ymax):
            continue
        ix = min(nx - 1, max(0, int((x_um - xmin) / tile_um)))
        iy = min(ny - 1, max(0, int((y_um - ymin) / tile_um)))
        row = ny - 1 - iy
        sums[row, ix] += float(values[r_px, c_px])
        counts[row, ix] += 1

    values_map = np.full((ny, nx), np.nan, dtype=np.float64)
    valid = counts > 0
    values_map[valid] = sums[valid] / counts[valid]

    out_csv_path = Path(out_csv)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with out_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["tile_x0_um", "tile_y0_um", "tile_x1_um", "tile_y1_um", "count", metric_name])
        for row in range(ny):
            for col in range(nx):
                y0 = ymin + (ny - 1 - row) * tile_um
                x0 = xmin + col * tile_um
                x1 = min(xmax, x0 + tile_um)
                y1 = min(ymax, y0 + tile_um)
                metric_val = values_map[row, col]
                writer.writerow(
                    [
                        f"{x0:.6f}",
                        f"{y0:.6f}",
                        f"{x1:.6f}",
                        f"{y1:.6f}",
                        int(counts[row, col]),
                        "" if np.isnan(metric_val) else f"{metric_val:.10f}",
                    ]
                )
    write_metrics_metadata(
        out_csv_path,
        metric_scope="per_tile",
        extra={"metric_name": metric_name, "tile_um": float(tile_um)},
    )

    out_png_path = _render_heatmap(
        values=values_map,
        bbox_um=bbox_um,
        out_png=Path(out_png),
        title=title,
        cbar_label=metric_name,
    )
    return LocalMapResult(csv_path=out_csv_path, png_path=out_png_path, values=values_map, counts=counts)
