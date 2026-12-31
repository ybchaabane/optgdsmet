"""Unit tests for synthetic validation metrics that do not need gdsfactory."""

from __future__ import annotations

import numpy as np

from optgdsmet.geometry.frame import GdsFrame
from optgdsmet.validation.metrics import (
    mask_iou,
    pose_error_um,
    resample_mask_to_frame,
    sample_image_grid,
)


def test_pose_error_is_zero_for_identical_transforms() -> None:
    transform = np.array(
        [[0.08, 0.0, 1.5], [0.0, -0.08, 20.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    scores = pose_error_um((120, 160), transform, transform)
    assert scores["pose_rms_um"] == 0.0
    assert scores["pose_sample_count"] == sample_image_grid((120, 160)).shape[0]


def test_pose_error_recovers_known_translation() -> None:
    truth = np.array(
        [[0.1, 0.0, 0.0], [0.0, -0.1, 10.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    estimated = truth.copy()
    estimated[0, 2] += 0.3
    scores = pose_error_um((80, 80), estimated, truth, step_px=16)
    assert scores["pose_rms_um"] is not None
    assert abs(float(scores["pose_rms_um"]) - 0.3) < 1e-9


def test_mask_iou_and_resample_round_trip() -> None:
    mask = np.zeros((20, 30), dtype=np.uint8)
    mask[4:12, 6:18] = 1
    assert mask_iou(mask, mask) == 1.0
    frame = GdsFrame(bbox_um=(0.0, 0.0, 3.0, 2.0), pixel_size_um=0.1)
    affine = np.array(
        [[0.1, 0.0, 0.05], [0.0, -0.1, 1.95], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    resampled = resample_mask_to_frame(mask, affine, frame)
    assert resampled.shape == (20, 30)
    assert mask_iou(mask, resampled) > 0.95
