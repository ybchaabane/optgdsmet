"""Phase-10 validation matrix tests with explicit acceptance thresholds."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from optgdsmet.config import FiducialSpec
from optgdsmet.registration.alignment import (
    estimate_affine_ransac,
    estimate_pixel_size_um,
    points_apply_transform,
    warp_image_to_gds,
)
from optgdsmet.reports.qc import detect_microscope_edges
from optgdsmet.vision.fiducials import detect_fiducials
from optgdsmet.vision.synthetic import generate_synthetic_fiducial_image

ACCEPTANCE = {
    "e2e_median_err_um": 0.35,
    "sweep_max_err_px": 2.8,
    "real_like_rms_um": 0.75,
    "real_like_edge_pixels_min": 300,
}


def _match_detected_to_truth(detected_xy: np.ndarray, truth_xy: np.ndarray) -> np.ndarray:
    matched = np.zeros_like(truth_xy)
    remaining = set(range(detected_xy.shape[0]))
    for i, pt in enumerate(truth_xy):
        best = min(remaining, key=lambda j: float(np.hypot(*(detected_xy[j] - pt))))
        matched[i] = detected_xy[best]
        remaining.remove(best)
    return matched


def test_synthetic_end_to_end_registration_known_shift() -> None:
    """Synthetic image -> detect fiducials -> recover known px->um transform."""
    truth_px = np.array([(120.0, 120.0), (120.0, 520.0), (760.0, 520.0)], dtype=np.float64)
    image = generate_synthetic_fiducial_image(
        image_shape=(680, 920),
        centers_px=[tuple(p) for p in truth_px],
        box_size_px=90,
        cross_thickness_px=5,
        noise_sigma=2.0,
    )

    det = detect_fiducials(
        image,
        FiducialSpec(
            expected_size_px=90.0,
            search_radius_px=45.0,
            min_contrast=0.05,
            min_score=0.30,
            max_detections=3,
            expected_count=3,
            corner_mode="tl_bl_br",
            exclude_bottom_frac=0.0,
        ),
    )
    assert len(det) == 3
    detected_px = np.asarray([(d.x_px, d.y_px) for d in det], dtype=np.float64)
    matched_px = _match_detected_to_truth(detected_px, truth_px)

    true_t = np.array(
        [[0.061, 0.001, 5.2], [-0.0008, 0.0605, 9.8], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    gds_um = points_apply_transform(truth_px, true_t)
    fit = estimate_affine_ransac(matched_px, gds_um, model="affine", ransac_reproj_threshold_um=0.8)
    pred_um = points_apply_transform(matched_px, fit.transform_px_to_um)
    err_um = np.linalg.norm(pred_um - gds_um, axis=1)

    assert float(np.median(err_um)) < ACCEPTANCE["e2e_median_err_um"]
    assert fit.residuals.rms_um < 0.6


@pytest.mark.parametrize(
    ("noise_sigma", "blur_sigma", "max_err_px"),
    [
        (1.5, 0.8, 1.5),
        (2.5, 1.2, 2.0),
        (4.0, 1.8, ACCEPTANCE["sweep_max_err_px"]),
    ],
)
def test_detection_robustness_sweep(noise_sigma: float, blur_sigma: float, max_err_px: float) -> None:
    """Detection should remain within bounded error under blur/noise sweeps."""
    truth_px = np.array([(120.0, 120.0), (120.0, 520.0), (760.0, 520.0)], dtype=np.float64)
    base = generate_synthetic_fiducial_image(
        image_shape=(680, 920),
        centers_px=[tuple(p) for p in truth_px],
        box_size_px=90,
        cross_thickness_px=5,
        noise_sigma=noise_sigma,
    ).astype(np.float32)
    image = cv2.GaussianBlur(base, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    image_u8 = np.clip(image, 0, 255).astype(np.uint8)

    det = detect_fiducials(
        image_u8,
        FiducialSpec(
            expected_size_px=90.0,
            search_radius_px=45.0,
            min_contrast=0.05,
            min_score=0.28,
            max_detections=3,
            expected_count=3,
            corner_mode="tl_bl_br",
            exclude_bottom_frac=0.0,
        ),
    )
    assert len(det) == 3
    detected_px = np.asarray([(d.x_px, d.y_px) for d in det], dtype=np.float64)
    matched_px = _match_detected_to_truth(detected_px, truth_px)
    err_px = np.linalg.norm(matched_px - truth_px, axis=1)
    assert float(np.max(err_px)) < max_err_px


def test_real_like_regression_fixture_pipeline() -> None:
    """Deterministic real-like fixture should satisfy baseline acceptance thresholds."""
    h, w = 700, 960
    yy, xx = np.mgrid[0:h, 0:w]
    background = 178.0 + 0.015 * xx + 0.010 * yy + 8.0 * np.sin(xx / 70.0) + 4.0 * np.cos(yy / 90.0)
    rng = np.random.default_rng(123)
    background += rng.normal(0.0, 2.5, size=(h, w))
    image = np.clip(background, 0, 255).astype(np.float32)

    truth_px = np.array([(130.0, 140.0), (130.0, 560.0), (800.0, 560.0)], dtype=np.float64)
    marks = generate_synthetic_fiducial_image(
        image_shape=(h, w),
        centers_px=[tuple(p) for p in truth_px],
        box_size_px=92,
        cross_thickness_px=5,
        noise_sigma=0.0,
    ).astype(np.float32)
    image = np.minimum(image, marks)
    cv2.rectangle(image, (250, 260), (770, 470), color=110, thickness=-1)
    image = cv2.GaussianBlur(image, (0, 0), sigmaX=1.0, sigmaY=1.0)
    image_u8 = np.clip(image, 0, 255).astype(np.uint8)

    det = detect_fiducials(
        image_u8,
        FiducialSpec(
            expected_size_px=92.0,
            search_radius_px=46.0,
            min_contrast=0.05,
            min_score=0.28,
            max_detections=3,
            expected_count=3,
            corner_mode="tl_bl_br",
            exclude_bottom_frac=0.0,
        ),
    )
    assert len(det) == 3
    detected_px = np.asarray([(d.x_px, d.y_px) for d in det], dtype=np.float64)
    matched_px = _match_detected_to_truth(detected_px, truth_px)

    true_t = np.array(
        [[0.0608, 0.0009, 4.6], [-0.0007, 0.0602, 10.4], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    gds_um = points_apply_transform(truth_px, true_t)
    fit = estimate_affine_ransac(matched_px, gds_um, model="affine", ransac_reproj_threshold_um=0.9)
    assert fit.residuals.rms_um < ACCEPTANCE["real_like_rms_um"]

    px_um = estimate_pixel_size_um(fit.transform_px_to_um)
    mapped_corners = points_apply_transform(
        np.array([[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]], dtype=np.float64),
        fit.transform_px_to_um,
    )
    xmin, ymin = np.min(mapped_corners, axis=0) - 2.0
    xmax, ymax = np.max(mapped_corners, axis=0) + 2.0
    warped = warp_image_to_gds(image_u8, fit.transform_px_to_um, bbox_um=(xmin, ymin, xmax, ymax), pixel_size_um=px_um)
    edges = detect_microscope_edges(warped.warped_image, edge_strength_quantile=0.70, min_component_area_px=30)
    assert int(np.sum(edges > 0)) > ACCEPTANCE["real_like_edge_pixels_min"]
