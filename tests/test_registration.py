"""Tests for affine registration estimation."""

from __future__ import annotations

import numpy as np

from optgdsmet.registration.alignment import (
    estimate_affine_ransac,
    estimate_registration_auto_model,
    points_apply_transform,
)


def test_affine_ransac_recovers_known_transform() -> None:
    """RANSAC affine fit should recover synthetic ground truth within tolerance."""
    rng = np.random.default_rng(42)
    src = rng.uniform(low=[0.0, 0.0], high=[400.0, 300.0], size=(30, 2))

    true = np.array(
        [
            [0.08, 0.01, 5.0],
            [-0.005, 0.075, 10.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    dst_clean = points_apply_transform(src, true)
    dst_noisy = dst_clean + rng.normal(0.0, 0.05, size=dst_clean.shape)

    outlier_idx = np.array([2, 11, 19])
    dst_noisy[outlier_idx] += rng.normal(0.0, 2.0, size=(len(outlier_idx), 2))

    fit = estimate_affine_ransac(
        src,
        dst_noisy,
        ransac_reproj_threshold_um=0.4,
        confidence=0.999,
        max_iters=10000,
    )

    predicted = points_apply_transform(src, fit.transform_px_to_um)
    residual_norm = np.linalg.norm(predicted - dst_clean, axis=1)

    assert float(np.median(residual_norm)) < 0.15
    assert np.allclose(fit.transform_px_to_um[:2, :], true[:2, :], atol=0.2)
    inlier_rms = float(
        np.sqrt(np.mean(np.sum((predicted[fit.inlier_mask] - dst_clean[fit.inlier_mask]) ** 2, axis=1)))
    )
    assert inlier_rms < 0.2


def test_auto_model_prefers_similarity_with_three_points() -> None:
    """Auto model selection should use similarity when only three correspondences exist."""
    src = np.array([[10.0, 10.0], [10.0, 60.0], [90.0, 60.0]], dtype=np.float64)
    true = np.array(
        [
            [0.08, -0.002, 4.0],
            [0.002, 0.08, 12.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dst = points_apply_transform(src, true)
    fit, model = estimate_registration_auto_model(src, dst)
    assert model == "similarity"
    pred = points_apply_transform(src, fit.transform_px_to_um)
    assert float(np.max(np.linalg.norm(pred - dst, axis=1))) < 1e-3
