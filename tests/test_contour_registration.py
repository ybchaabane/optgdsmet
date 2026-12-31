"""Tests for fiducial-free contour registration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from optgdsmet.gds.layout import read_gds_polygons
from optgdsmet.gds.rasterize import compute_bbox_from_polygons, rasterize_polygons
from optgdsmet.registration.alignment import warp_image_to_gds
from optgdsmet.registration.contour import register_fiducial_free
from optgdsmet.registration.quality import measure_overlay_quality
from optgdsmet.vision.microscope import load_microscope_image

pytest.importorskip("gdsfactory")

from optgdsmet.synth import generate_synthetic_demo  # noqa: E402


def _overlay_median(image_path: Path, gds_path: Path, transform: np.ndarray) -> float:
    polygons = read_gds_polygons(gds_path)
    bbox = compute_bbox_from_polygons(polygons, margin_um=0.0)
    pixel_size_um = 0.04
    image = load_microscope_image(image_path)
    mask = rasterize_polygons(polygons, pixel_size_um, bbox).mask
    warped = warp_image_to_gds(image, transform, bbox, pixel_size_um).warped_image
    quality = measure_overlay_quality(warped, mask, pixel_size_um)
    return float(quality.median_edge_residual_um)


def test_contour_registration_recovers_synthetic_pose(tmp_path: Path) -> None:
    """Contour registration should align synthetic SEM and phase images without fiducials."""
    demo = generate_synthetic_demo(tmp_path / "synth", seed=9, with_fiducials=False)
    polygons = read_gds_polygons(demo.gds_path)
    bbox = compute_bbox_from_polygons(polygons, margin_um=0.0)
    truth = json.loads(demo.truth_path.read_text(encoding="utf-8"))

    for image_path, key in (
        (demo.sem_image_path, "sem_px_to_gds"),
        (demo.phase_image_path, "phase_px_to_gds"),
    ):
        image = load_microscope_image(image_path)
        result = register_fiducial_free(
            image=image,
            polygons=polygons,
            bbox_um=bbox,
            pixel_size_um=0.04,
        )
        median = _overlay_median(image_path, demo.gds_path, result.transform_px_to_um)
        gt_median = _overlay_median(
            image_path,
            demo.gds_path,
            np.asarray(truth[key], dtype=np.float64),
        )
        assert np.isfinite(median)
        assert median < 0.20
        assert median <= gt_median + 0.08
