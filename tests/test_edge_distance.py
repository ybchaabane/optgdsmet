"""Tests for signed edge-distance metrology."""

from __future__ import annotations

import numpy as np

from optgdsmet.metrology.edge_distance import (
    compute_signed_edge_distance_um,
    write_edge_distance_stats_csv,
)


def test_signed_edge_distance_has_expected_sign() -> None:
    """Distances should be positive outside design and negative inside."""
    design = np.zeros((120, 120), dtype=np.uint8)
    design[30:91, 30:91] = 1

    edges = np.zeros_like(design)
    # Outside left boundary by 2 px.
    edges[40:81, 28] = 255
    # Inside left boundary by 2 px.
    edges[40:81, 32] = 255

    result = compute_signed_edge_distance_um(edges, design, pixel_size_um=0.1)
    signed = result.signed_distance_um

    outside_val = float(np.median(signed[40:81, 28]))
    inside_val = float(np.median(signed[40:81, 32]))

    assert outside_val > 0.0
    assert inside_val < 0.0
    assert abs(abs(outside_val) - 0.2) < 0.09
    assert abs(abs(inside_val) - 0.2) < 0.09
    assert result.summary.count == 82
    assert result.summary.outside_count > 0
    assert result.summary.inside_count > 0


def test_signed_edge_distance_empty_edge_mask() -> None:
    """Empty edge mask should return zero-valued summary without failure."""
    design = np.zeros((32, 32), dtype=np.uint8)
    design[8:24, 8:24] = 1
    edges = np.zeros_like(design)

    result = compute_signed_edge_distance_um(edges, design, pixel_size_um=0.1)
    assert result.summary.count == 0
    assert result.summary.max_abs_um == 0.0


def test_edge_distance_stats_writes_metadata_sidecar(tmp_path) -> None:
    design = np.zeros((24, 24), dtype=np.uint8)
    design[6:18, 6:18] = 1
    edges = np.zeros_like(design)
    edges[6:18, 5] = 255
    result = compute_signed_edge_distance_um(edges, design, pixel_size_um=0.1)
    out = tmp_path / "edge_distance_stats.csv"
    write_edge_distance_stats_csv(out, result.summary)
    assert out.exists()
    assert out.with_suffix(".csv.meta.json").exists()
