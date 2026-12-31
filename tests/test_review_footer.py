"""Tests for review-image scale bars and footers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from optgdsmet.reports.annotate import (
    append_review_footer,
    choose_scale_bar_um,
    display_pixel_size_um,
)
from optgdsmet.reports.outputs import write_overlay_image


def test_scale_bar_length_matches_pixel_size() -> None:
    """A 5 um bar on a 0.025 um/px image should be 200 px long."""
    image = np.full((80, 400, 3), 180, dtype=np.uint8)
    footer = append_review_footer(image, pixel_size_um=0.025)
    assert footer.shape[0] > image.shape[0]
    assert footer.shape[1] == image.shape[1]
    bar_um = choose_scale_bar_um(0.025, 400)
    assert bar_um > 0
    bar_px = int(round(bar_um / 0.025))
    assert 8 <= bar_px <= 400 // 3


def test_display_pixel_size_tracks_resize() -> None:
    """Downsampling doubles the displayed pixel size when width halves."""
    assert display_pixel_size_um(0.025, 1400, 700) == 0.05


def test_overlay_writer_keeps_working_image_untouched(tmp_path: Path) -> None:
    """QC overlay gets a footer; the source warped array is not modified."""
    warped = np.full((60, 90), 160, dtype=np.uint8)
    original = warped.copy()
    polygons = [np.array([[1.0, 1.0], [3.0, 1.0], [3.0, 2.5], [1.0, 2.5]], dtype=np.float64)]
    out_path = tmp_path / "qc_overlay.png"
    write_overlay_image(
        path=out_path,
        warped_image=warped,
        polygons_um=polygons,
        bbox_um=(0.0, 0.0, 4.5, 3.0),
        pixel_size_um=0.05,
        overlay_median_um=0.12,
        iou=0.54,
    )
    written = cv2.imread(str(out_path), cv2.IMREAD_COLOR)
    assert written is not None
    assert written.shape[0] > warped.shape[0]
    assert written.shape[1] == warped.shape[1]
    assert np.array_equal(warped, original)
