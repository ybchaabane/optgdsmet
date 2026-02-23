"""Robust registration tests: outlier rejection and ECC refinement."""

from __future__ import annotations

import cv2
import numpy as np

from optgdsmet.registration.alignment import (
    estimate_affine_ransac,
    refine_affine_with_ecc,
    split_inlier_outlier_indices,
    warp_image_to_gds,
)


def test_outlier_rejection_marks_excluded_points() -> None:
    """RANSAC inlier mask should exclude injected outliers."""
    rng = np.random.default_rng(5)
    src = rng.uniform([0.0, 0.0], [300.0, 250.0], size=(25, 2))

    true = np.array(
        [
            [0.09, 0.01, 4.0],
            [-0.008, 0.08, 7.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    hom = np.column_stack([src, np.ones((src.shape[0], 1))])
    dst = (true @ hom.T).T[:, :2]
    dst += rng.normal(0.0, 0.03, size=dst.shape)

    outlier_idx = np.array([1, 8, 17])
    dst[outlier_idx] += rng.normal(0.0, 1.5, size=(len(outlier_idx), 2))

    fit = estimate_affine_ransac(src, dst, ransac_reproj_threshold_um=0.35)
    inlier_i, outlier_i = split_inlier_outlier_indices(fit.inlier_mask)

    assert len(outlier_i) >= 2
    assert len(inlier_i) + len(outlier_i) == src.shape[0]


def test_ecc_refinement_improves_alignment_error() -> None:
    """ECC refinement should reduce design-mask mismatch for a perturbed transform."""
    h, w = 220, 260
    design = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(design, (60, 70), (200, 145), 255, thickness=-1)

    moving = cv2.warpAffine(
        design,
        np.array([[1.0, 0.0, 6.0], [0.0, 1.0, -4.0]], dtype=np.float32),
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    image = moving.copy()
    bbox_um = (0.0, 0.0, float(w), float(h))
    pixel_size_um = 1.0

    # Deliberately imperfect initial mapping from image px to GDS um
    init = np.array(
        [
            [1.0, 0.0, -2.0],
            [0.0, 1.0, 1.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    warped_before = warp_image_to_gds(image, init, bbox_um=bbox_um, pixel_size_um=pixel_size_um).warped_image
    err_before = float(np.mean(np.abs(warped_before.astype(np.float32) - design.astype(np.float32))))

    refined, _ = refine_affine_with_ecc(
        image=image,
        transform_px_to_um=init,
        design_mask_gds_frame=design,
        bbox_um=bbox_um,
        pixel_size_um=pixel_size_um,
        number_of_iterations=80,
    )
    warped_after = warp_image_to_gds(image, refined, bbox_um=bbox_um, pixel_size_um=pixel_size_um).warped_image
    err_after = float(np.mean(np.abs(warped_after.astype(np.float32) - design.astype(np.float32))))

    assert err_after < err_before
