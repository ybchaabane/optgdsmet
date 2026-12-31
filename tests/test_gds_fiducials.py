"""Tests for automatic GDS fiducial center inference."""

from __future__ import annotations

import cv2
import numpy as np

from optgdsmet.gds.fiducials import (
    find_fiducial_regions,
    gap_touches_exclusion,
    infer_corner_fiducials_from_gds_mask,
    point_in_exclusion,
)


def test_infer_corner_fiducials_from_gds_mask() -> None:
    """Inference should recover TL/BL/BR components from a synthetic mask."""
    h, w = 600, 900
    mask = np.zeros((h, w), dtype=np.uint8)
    # Corner fiducials
    cv2.rectangle(mask, (60, 60), (140, 140), color=1, thickness=-1)  # TL
    cv2.rectangle(mask, (60, 460), (140, 540), color=1, thickness=-1)  # BL
    cv2.rectangle(mask, (740, 460), (820, 540), color=1, thickness=-1)  # BR
    # Large center content should not be selected as a fiducial
    cv2.rectangle(mask, (250, 220), (650, 380), color=1, thickness=-1)

    affine = np.array(
        [
            [0.05, 0.0, 10.0],
            [0.0, -0.05, 50.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    inferred = infer_corner_fiducials_from_gds_mask(mask, pixel_to_gds_affine=affine)

    assert inferred.ids == ["TL", "BL", "BR"]
    assert inferred.points_px.shape == (3, 2)
    assert inferred.points_um.shape == (3, 2)
    # TL should be above BL in image pixels (smaller row value).
    assert inferred.points_px[0, 1] < inferred.points_px[1, 1]


def test_infer_uses_bbox_center_not_skewed_centroid() -> None:
    """Asymmetric corner shape should still return geometric box center."""
    h, w = 500, 700
    mask = np.zeros((h, w), dtype=np.uint8)
    # TL and BL straightforward
    cv2.rectangle(mask, (40, 40), (120, 120), color=1, thickness=-1)
    cv2.rectangle(mask, (40, 360), (120, 440), color=1, thickness=-1)
    # BR fiducial with extra southwest protrusion that skews centroid
    cv2.rectangle(mask, (560, 360), (640, 440), color=1, thickness=-1)
    cv2.rectangle(mask, (520, 420), (560, 480), color=1, thickness=-1)

    affine = np.eye(3, dtype=np.float64)
    inferred = infer_corner_fiducials_from_gds_mask(mask, pixel_to_gds_affine=affine)
    br = inferred.points_px[2]

    # BBox center of BR composite is near (580, 420)
    assert abs(float(br[0]) - 580.0) < 3.0
    assert abs(float(br[1]) - 420.0) < 3.0


def test_find_fiducial_regions_covers_corner_marks() -> None:
    h, w = 600, 900
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask, (60, 60), (140, 140), color=1, thickness=-1)
    cv2.rectangle(mask, (60, 460), (140, 540), color=1, thickness=-1)
    cv2.rectangle(mask, (740, 460), (820, 540), color=1, thickness=-1)
    cv2.rectangle(mask, (250, 220), (650, 380), color=1, thickness=-1)
    regions = find_fiducial_regions(mask, pixel_to_gds_affine=np.eye(3, dtype=np.float64))
    assert regions is not None
    assert regions.ids == ["TL", "BL", "BR"]
    assert int(regions.exclusion_mask[100, 100]) == 1
    assert int(regions.exclusion_mask[300, 450]) == 0


def test_gap_touches_exclusion_when_either_feature_is_a_fiducial() -> None:
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[0:10, 0:10] = 1
    bbox_um = (0.0, 0.0, 40.0, 40.0)
    pixel_size_um = 1.0
    assert point_in_exclusion((2.0, 38.0), mask, bbox_um, pixel_size_um)
    assert not point_in_exclusion((20.0, 20.0), mask, bbox_um, pixel_size_um)
    assert gap_touches_exclusion((2.0, 38.0), (20.0, 20.0), mask, bbox_um, pixel_size_um)
    assert not gap_touches_exclusion((18.0, 20.0), (24.0, 20.0), mask, bbox_um, pixel_size_um)
