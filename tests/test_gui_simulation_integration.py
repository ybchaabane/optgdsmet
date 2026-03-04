"""Tests for GUI-side simulation geometry extraction helpers."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import gdstk
import numpy as np

from optgdsmet.gds.layout import read_gds_polygons
from optgdsmet.gds.rasterize import rasterize_polygons
from optgdsmet.gui.dash_app import (
    _extract_geometry_bitmap_for_sim,
    _run_simulation_script,
)


def test_extract_geometry_bitmap_white_bg_black_geometry(tmp_path: Path) -> None:
    """Extracted bitmap should follow simulation convention: white bg, black geometry."""
    gds_path = tmp_path / "design.gds"
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell("TOP")
    cell.add(gdstk.rectangle((5.0, 6.0), (11.0, 20.0), layer=1, datatype=0))
    cell.add(gdstk.rectangle((18.0, 6.0), (25.0, 20.0), layer=1, datatype=0))
    lib.write_gds(gds_path)

    transform_path = tmp_path / "transform.json"
    transform_path.write_text(
        json.dumps(
            {
                "bbox_um": {"xmin": 0.0, "ymin": 0.0, "xmax": 30.0, "ymax": 25.0},
                "pixel_size_um": 1.0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    polygons = read_gds_polygons(gds_path)
    design = rasterize_polygons(polygons, pixel_size_um=1.0, bbox_um=(0.0, 0.0, 30.0, 25.0)).mask
    warped = np.full(design.shape, 220, dtype=np.uint8)
    warped[design > 0] = 40
    warped_path = tmp_path / "warped_to_gds.png"
    assert cv2.imwrite(str(warped_path), warped)

    bitmap_path = tmp_path / "simulation" / "geometry_bitmap.png"
    metadata_path = tmp_path / "simulation" / "geometry_bitmap.json"
    metadata = _extract_geometry_bitmap_for_sim(
        warped_image_path=warped_path,
        transform_json_path=transform_path,
        gds_path=gds_path,
        out_bitmap_path=bitmap_path,
        out_metadata_path=metadata_path,
    )

    out = cv2.imread(str(bitmap_path), cv2.IMREAD_GRAYSCALE)
    assert out is not None
    unique_vals = set(np.unique(out).tolist())
    assert unique_vals.issubset({0, 255})
    assert int(np.count_nonzero(out == 0)) > 0
    assert int(np.count_nonzero(out == 255)) > 0
    assert out.shape == (
        int(metadata["design_bbox_px"]["height"]),
        int(metadata["design_bbox_px"]["width"]),
    )


def test_run_simulation_script_named_args_invocation(tmp_path: Path) -> None:
    """Simulation runner should invoke Python script with named arguments."""
    script_path = tmp_path / "sim_script.py"
    script_path.write_text(
        "\n".join(
            [
                "from __future__ import annotations",
                "import argparse",
                "from pathlib import Path",
                "parser = argparse.ArgumentParser()",
                "parser.add_argument('--geometry-bitmap', required=True)",
                "parser.add_argument('--gds', required=True)",
                "parser.add_argument('--warped-image', required=True)",
                "parser.add_argument('--transform-json', required=True)",
                "parser.add_argument('--out-dir', required=True)",
                "args = parser.parse_args()",
                "out_dir = Path(args.out_dir)",
                "out_dir.mkdir(parents=True, exist_ok=True)",
                "(out_dir / 'sim_ok.txt').write_text(args.geometry_bitmap, encoding='utf-8')",
                "print('simulation-ok')",
            ]
        ),
        encoding="utf-8",
    )

    geometry_path = tmp_path / "geometry.png"
    gds_path = tmp_path / "design.gds"
    warped_path = tmp_path / "warped.png"
    transform_path = tmp_path / "transform.json"
    sim_out_dir = tmp_path / "sim_out"

    geometry_path.write_bytes(b"fake")
    gds_path.write_bytes(b"fake")
    warped_path.write_bytes(b"fake")
    transform_path.write_text("{}", encoding="utf-8")

    ok, message = _run_simulation_script(
        script_path=script_path,
        geometry_bitmap_path=geometry_path,
        gds_path=gds_path,
        warped_path=warped_path,
        transform_path=transform_path,
        sim_out_dir=sim_out_dir,
    )
    assert ok
    assert "Simulation completed using named-args invocation." in message
    assert (sim_out_dir / "sim_ok.txt").exists()
