"""Design-prior extraction should fill ridge-like printed features."""

from __future__ import annotations

import cv2
import numpy as np

from optgdsmet.metrology.printed import extract_printed_mask


def test_design_prior_fill_recovers_interior_of_ridge_features() -> None:
    prior = np.zeros((120, 160), dtype=np.uint8)
    cv2.rectangle(prior, (30, 25), (120, 90), 255, thickness=-1)

    image = np.full((120, 160), 200, dtype=np.uint8)
    # Ridge-like outline rather than a filled interior.
    cv2.rectangle(image, (30, 25), (120, 90), 40, thickness=3)

    without_prior = extract_printed_mask(image, design_prior_mask=None)
    with_prior = extract_printed_mask(image, design_prior_mask=prior)

    prior_bool = prior > 0
    iou_plain = float(np.logical_and(without_prior > 0, prior_bool).sum()) / float(
        np.logical_or(without_prior > 0, prior_bool).sum()
    )
    iou_prior = float(np.logical_and(with_prior > 0, prior_bool).sum()) / float(
        np.logical_or(with_prior > 0, prior_bool).sum()
    )
    assert iou_prior > iou_plain
    assert iou_prior > 0.6
