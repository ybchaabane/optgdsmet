"""GDS layout loading utilities."""

from __future__ import annotations

from pathlib import Path

import gdstk
import numpy as np

PolygonArray = np.ndarray


def _auto_select_cell(library: gdstk.Library) -> gdstk.Cell:
    """Select a top-level cell deterministically, preferring real geometry."""
    top_cells = library.top_level()
    if not top_cells:
        raise ValueError("No top-level cells found in GDS file.")

    scored: list[tuple[tuple[float, float, str], gdstk.Cell]] = []
    for cell in top_cells:
        polygons = cell.get_polygons(apply_repetitions=True, include_paths=True)
        count = float(len(polygons))
        if count <= 0:
            continue

        points = [np.asarray(poly.points, dtype=np.float64) for poly in polygons if poly.points.shape[0] >= 3]
        if points:
            stacked = np.vstack(points)
            span = np.max(stacked, axis=0) - np.min(stacked, axis=0)
            area_proxy = float(max(0.0, span[0]) * max(0.0, span[1]))
        else:
            area_proxy = 0.0

        # Metadata/helper cells often use $$$... names; deprioritize them.
        name_bonus = 0.0 if cell.name.startswith("$$$") else 1.0
        scored.append(((count, area_proxy + name_bonus, cell.name), cell))

    if not scored:
        return top_cells[0]

    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1]


def read_gds_polygons(
    gds_path: str | Path, cell_name: str | None = None, layers: list[int] | None = None
) -> list[PolygonArray]:
    """Read polygons from a GDS file as XY coordinates in microns."""
    path = Path(gds_path)
    if not path.exists():
        raise ValueError(f"GDS file does not exist: {path}")

    library = gdstk.read_gds(path)

    if cell_name is None:
        cell = _auto_select_cell(library)
    else:
        cell = library.cell_dict.get(cell_name)
        if cell is None:
            raise ValueError(f"Cell not found in GDS file: {cell_name}")

    polygons = cell.get_polygons(apply_repetitions=True, include_paths=True)
    selected_layers = set(layers) if layers is not None else None

    result: list[PolygonArray] = []
    for polygon in polygons:
        if selected_layers is not None and polygon.layer not in selected_layers:
            continue
        points = np.asarray(polygon.points, dtype=np.float64)
        if points.shape[0] >= 3:
            result.append(points)

    if not result:
        raise ValueError("No polygons found for requested filters.")

    return result
