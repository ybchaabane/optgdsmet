"""Matching tests for fiducial correspondence strategies."""

from __future__ import annotations

import numpy as np

from optgdsmet.registration.alignment import FiducialTable, match_fiducials


def test_auto_matching_uses_corner_labels_when_ids_do_not_overlap() -> None:
    """Auto matching should map TL/BL/BR image points to inferred GDS corners."""
    px = FiducialTable(
        ids=["TL", "BL", "BR"],
        points=np.array(
            [
                [120.0, 80.0],
                [120.0, 420.0],
                [560.0, 420.0],
            ],
            dtype=np.float64,
        ),
    )
    gds = FiducialTable(
        ids=["F1", "F2", "F3", "F4"],
        points=np.array(
            [
                [10.0, 10.0],  # BL
                [30.0, 10.0],  # BR
                [10.0, 30.0],  # TL
                [30.0, 30.0],  # TR
            ],
            dtype=np.float64,
        ),
    )

    matched = match_fiducials(px, gds, method="auto")
    assert matched.ids == ["TL", "BL", "BR"]
    assert np.allclose(
        matched.gds_um,
        np.array(
            [
                [10.0, 30.0],  # TL
                [10.0, 10.0],  # BL
                [30.0, 10.0],  # BR
            ],
            dtype=np.float64,
        ),
    )
