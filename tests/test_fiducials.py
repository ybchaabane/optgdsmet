"""Tests for fiducial detection on synthetic images."""

from __future__ import annotations

import cv2
import numpy as np

from optgdsmet.config import FiducialSpec
from optgdsmet.vision.fiducials import (
    _Candidate,
    _triangle_is_plausible,
    detect_fiducials,
    extract_fiducial_geometry,
    refine_fiducial_centers,
)
from optgdsmet.vision.synthetic import generate_synthetic_fiducial_image


def test_detect_fiducials_synthetic_subpixel_error() -> None:
    """Detected fiducial centers should be within 1 pixel on synthetic data."""
    truth = [(60.3, 55.7), (155.6, 82.4), (110.2, 160.8)]
    image = generate_synthetic_fiducial_image(
        image_shape=(220, 240),
        centers_px=truth,
        box_size_px=36,
        cross_thickness_px=3,
        noise_sigma=1.5,
    )

    detections = detect_fiducials(
        image,
        config=FiducialSpec(expected_size_px=36.0, search_radius_px=25.0, min_contrast=0.05),
    )

    assert len(detections) >= len(truth)

    detected_points = np.array([(d.x_px, d.y_px) for d in detections[: len(truth)]], dtype=np.float64)
    truth_points = np.array(truth, dtype=np.float64)

    errors: list[float] = []
    for tx, ty in truth_points:
        dists = np.hypot(detected_points[:, 0] - tx, detected_points[:, 1] - ty)
        errors.append(float(np.min(dists)))

    assert max(errors) < 1.0


def test_detect_fiducials_corner_mode_restricts_to_three_corner_marks() -> None:
    """Corner-prior mode should return only TL/BL/BR large fiducials."""
    truth = [(120.0, 120.0), (120.0, 520.0), (760.0, 520.0)]
    image = generate_synthetic_fiducial_image(
        image_shape=(640, 900),
        centers_px=truth,
        box_size_px=90,
        cross_thickness_px=5,
        noise_sigma=2.0,
    )

    rng = np.random.default_rng(3)
    for _ in range(40):
        cx = int(rng.integers(30, 870))
        cy = int(rng.integers(20, 580))
        cv2.rectangle(image, (cx - 8, cy - 8), (cx + 8, cy + 8), color=20, thickness=1)
        cv2.line(image, (cx - 5, cy), (cx + 5, cy), color=20, thickness=1)
        cv2.line(image, (cx, cy - 5), (cx, cy + 5), color=20, thickness=1)

    detections = detect_fiducials(
        image,
        config=FiducialSpec(
            expected_size_px=90.0,
            search_radius_px=40.0,
            min_contrast=0.05,
            min_score=0.35,
            max_detections=3,
            expected_count=3,
            corner_mode="tl_bl_br",
            exclude_bottom_frac=0.0,
        ),
    )

    assert len(detections) == 3
    detected_points = np.array([(d.x_px, d.y_px) for d in detections], dtype=np.float64)
    truth_points = np.array(truth, dtype=np.float64)
    worst = 0.0
    for tx, ty in truth_points:
        dists = np.hypot(detected_points[:, 0] - tx, detected_points[:, 1] - ty)
        worst = max(worst, float(np.min(dists)))
    assert worst < 3.0


def test_refine_fiducial_centers_improves_initial_guesses() -> None:
    """Local refinement should move guesses closer to synthetic fiducial centers."""
    truth = np.array([(80.0, 70.0), (210.0, 100.0), (150.0, 190.0)], dtype=np.float64)
    image = generate_synthetic_fiducial_image(
        image_shape=(280, 320),
        centers_px=[tuple(p) for p in truth],
        box_size_px=44,
        cross_thickness_px=4,
        noise_sigma=1.2,
    )
    guesses = truth + np.array([[4.2, -3.3], [-3.6, 3.8], [2.7, 2.9]], dtype=np.float64)
    refined = refine_fiducial_centers(image, guesses, window_size_px=61)

    err_before = np.mean(np.linalg.norm(guesses - truth, axis=1))
    err_after = np.mean(np.linalg.norm(refined - truth, axis=1))
    assert err_after < err_before


def test_extract_fiducial_geometry_has_offsets_and_contrast() -> None:
    """Geometry extraction should compute box-relative offsets and local contrast."""
    truth = [(100.0, 90.0)]
    image = generate_synthetic_fiducial_image(
        image_shape=(180, 220),
        centers_px=truth,
        box_size_px=40,
        cross_thickness_px=3,
        noise_sigma=1.0,
    )
    detections = detect_fiducials(
        image,
        config=FiducialSpec(expected_size_px=40.0, search_radius_px=25.0, min_contrast=0.05),
    )
    assert detections
    geom = extract_fiducial_geometry(image, detections[:1], ids=["TL"])
    assert len(geom) == 1
    assert geom[0].id == "TL"
    assert geom[0].box_w_px > 0 and geom[0].box_h_px > 0
    assert 0.0 <= geom[0].local_contrast <= 1.0


def test_triangle_plausibility_rejects_collinear_marks() -> None:
    good = [
        _Candidate(10.0, 10.0, 0.9, (0, 0, 20, 20)),
        _Candidate(10.0, 80.0, 0.9, (0, 0, 20, 20)),
        _Candidate(90.0, 80.0, 0.9, (0, 0, 20, 20)),
    ]
    bad = [
        _Candidate(10.0, 10.0, 0.9, (0, 0, 20, 20)),
        _Candidate(40.0, 12.0, 0.9, (0, 0, 20, 20)),
        _Candidate(80.0, 11.0, 0.9, (0, 0, 20, 20)),
    ]
    assert _triangle_is_plausible(good)
    assert not _triangle_is_plausible(bad)
