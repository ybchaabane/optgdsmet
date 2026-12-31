"""Tests for overlay-quality metrics that remain useful for 3-point fits."""

from __future__ import annotations

import cv2
import numpy as np

from optgdsmet.registration.quality import measure_overlay_quality, triangle_consistency
from optgdsmet.reports.qc import detect_microscope_edges


def test_triangle_consistency_identity() -> None:
    pts = np.array([[0.0, 0.0], [0.0, 10.0], [12.0, 10.0]], dtype=np.float64)
    scale, angle = triangle_consistency(pts, pts)
    assert abs(scale - 1.0) < 1e-9
    assert angle < 1e-6


def test_triangle_consistency_detects_scale_error() -> None:
    gds = np.array([[0.0, 0.0], [0.0, 10.0], [12.0, 10.0]], dtype=np.float64)
    image = gds * 1.1
    scale, angle = triangle_consistency(image, gds)
    assert abs(scale - 1.1) < 1e-9
    assert angle < 1e-6


def test_overlay_quality_is_small_for_aligned_square() -> None:
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(mask, (40, 40), (160, 160), 1, thickness=-1)
    image = np.full((200, 200), 220, dtype=np.uint8)
    image[mask > 0] = 40
    image = cv2.GaussianBlur(image, (5, 5), 0)
    quality = measure_overlay_quality(image, mask, pixel_size_um=0.1)
    assert quality.sampled_edge_count > 0
    assert quality.median_edge_residual_um < 0.25

    shifted = np.full((200, 200), 220, dtype=np.uint8)
    cv2.rectangle(shifted, (46, 40), (166, 160), 40, thickness=-1)
    shifted = cv2.GaussianBlur(shifted, (5, 5), 0)
    shifted_quality = measure_overlay_quality(shifted, mask, pixel_size_um=0.1)
    assert shifted_quality.median_edge_residual_um > quality.median_edge_residual_um

    edges = detect_microscope_edges(image, design_mask=mask, max_design_distance_px=20.0)
    reused = measure_overlay_quality(image, mask, pixel_size_um=0.1, edges=edges)
    assert reused.sampled_edge_count == quality.sampled_edge_count
    assert reused.median_edge_residual_um == quality.median_edge_residual_um
