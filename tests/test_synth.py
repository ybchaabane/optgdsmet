"""Tests for synthetic GDS and microscope demo generation."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from optgdsmet.config import load_config
from optgdsmet.gds.layout import read_gds_polygons
from optgdsmet.vision.fiducials import detect_fiducials
from optgdsmet.vision.microscope import load_microscope_image

pytest.importorskip("gdsfactory")

from optgdsmet.synth import SyntheticSpec, generate_synthetic_demo  # noqa: E402


def _assert_microscopy_like(image: np.ndarray) -> None:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    unique = np.unique(gray)
    assert unique.size > 40
    assert float(gray.std()) > 6.0
    # Cartoon binary renders collapse to a handful of tones.
    hist = cv2.calcHist([gray], [0], None, [32], [0, 256]).ravel()
    assert float(hist.max() / hist.sum()) < 0.70


def test_generate_synthetic_demo_detects_three_fiducials(tmp_path: Path) -> None:
    """Generated SEM and phase-contrast images should expose three corner fiducials."""
    demo = generate_synthetic_demo(tmp_path / "synth", seed=3)
    polygons = read_gds_polygons(demo.gds_path)
    assert len(polygons) >= 6
    assert demo.sem_image_path.exists()
    assert demo.phase_image_path.exists()

    cfg = load_config(demo.config_path)
    for image_path in (demo.sem_image_path, demo.phase_image_path):
        image = load_microscope_image(image_path)
        _assert_microscopy_like(image)
        detections = detect_fiducials(image, cfg.fiducial_spec)
        assert len(detections) == 3
        xs = [det.x_px for det in detections]
        ys = [det.y_px for det in detections]
        height, width = image.shape[:2]
        assert min(xs) < 0.25 * width
        assert max(xs) > 0.60 * width
        assert min(ys) < 0.30 * height
        assert max(ys) > 0.55 * height
        boxes = [det.bbox_px[2] for det in detections]
        assert max(boxes) - min(boxes) <= 40
        truth = json.loads(demo.truth_path.read_text(encoding="utf-8"))
        key = "sem_px_to_gds" if image_path == demo.sem_image_path else "phase_px_to_gds"
        inverse = np.linalg.inv(np.asarray(truth[key], dtype=np.float64))
        expected = []
        for xy in truth["fiducials_um"].values():
            px = inverse @ np.array([xy[0], xy[1], 1.0], dtype=np.float64)
            expected.append(px[:2])
        expected_arr = np.asarray(expected, dtype=np.float64)
        detected_arr = np.asarray([[det.x_px, det.y_px] for det in detections], dtype=np.float64)
        for point in expected_arr:
            dist = np.linalg.norm(detected_arr - point[None, :], axis=1)
            assert float(dist.min()) < 12.0


def test_generate_synthetic_demo_without_fiducials(tmp_path: Path) -> None:
    """A no-fiducial layout should still write paired microscope images."""
    demo = generate_synthetic_demo(tmp_path / "synth_nofid", seed=5, with_fiducials=False)
    assert demo.has_fiducials is False
    cfg = load_config(demo.config_path)
    assert cfg.fiducial_spec.expected_count == 0
    image = load_microscope_image(demo.sem_image_path)
    _assert_microscopy_like(image)
    polygons = read_gds_polygons(demo.gds_path)
    assert len(polygons) >= 6


def test_validation_spec_writes_landmarks_and_truth_masks(tmp_path: Path) -> None:
    """Validation layouts keep three fiducials detectable and write unused landmarks."""
    demo = generate_synthetic_demo(
        tmp_path / "synth_val",
        spec=SyntheticSpec(seed=7, with_landmarks=True, write_truth_masks=True),
    )
    truth = json.loads(demo.truth_path.read_text(encoding="utf-8"))
    assert truth["has_landmarks"] is True
    assert set(truth["landmarks_um"]) == {"L1", "L2", "L3", "L4"}
    assert (demo.out_dir / "process_mask.png").exists()
    assert (demo.out_dir / "design_mask.png").exists()

    cfg = load_config(demo.config_path)
    image = load_microscope_image(demo.sem_image_path)
    detections = detect_fiducials(image, cfg.fiducial_spec)
    assert len(detections) == 3
