"""Tests for GDS cell selection and polygon loading."""

from __future__ import annotations

from pathlib import Path

import gdstk

from optgdsmet.gds.layout import read_gds_polygons


def test_read_gds_polygons_skips_context_top_cell(tmp_path: Path) -> None:
    """Auto cell selection should prefer real design geometry over context metadata cells."""
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    ctx = lib.new_cell("$$$CONTEXT_INFO$$$")
    ctx.add(gdstk.rectangle((0, 0), (1, 1), layer=0, datatype=0))

    top = lib.new_cell("TOP")
    top.add(gdstk.rectangle((0, 0), (20, 5), layer=1, datatype=0))
    top.add(gdstk.rectangle((30, 30), (40, 40), layer=1, datatype=0))

    gds_path = tmp_path / "two_top_cells.gds"
    lib.write_gds(gds_path)

    polygons = read_gds_polygons(gds_path)
    assert len(polygons) == 2
