"""Signed edge-distance metrics between warped microscope edges and GDS mask."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from optgdsmet.io.metadata import write_metrics_metadata


@dataclass(frozen=True)
class EdgeDistanceSummary:
    """Aggregate signed edge-distance metrics in microns."""

    count: int
    signed_mean_um: float
    signed_median_um: float
    mean_abs_um: float
    median_abs_um: float
    p95_abs_um: float
    max_abs_um: float
    inside_count: int
    outside_count: int


@dataclass(frozen=True)
class EdgeDistanceResult:
    """Per-edge signed distances (um) and summary statistics."""

    signed_distance_um: np.ndarray
    summary: EdgeDistanceSummary


def _as_binary_mask(mask: np.ndarray, *, name: str) -> np.ndarray:
    if mask.ndim != 2:
        raise ValueError(f"{name} must be a 2D array")
    return (mask > 0).astype(np.uint8)


def compute_signed_edge_distance_um(
    edge_mask: np.ndarray,
    design_mask: np.ndarray,
    pixel_size_um: float,
    exclusion_mask: np.ndarray | None = None,
) -> EdgeDistanceResult:
    """Compute signed nearest distance from edge pixels to design boundary.

    Sign convention:
    - positive: edge lies outside the design mask
    - negative: edge lies inside the design mask
    """
    if pixel_size_um <= 0:
        raise ValueError("pixel_size_um must be positive")

    edge = _as_binary_mask(edge_mask, name="edge_mask")
    design = _as_binary_mask(design_mask, name="design_mask")
    if edge.shape != design.shape:
        raise ValueError("edge_mask and design_mask must have the same shape")

    # Distance to opposite class (in px), then convert to signed um.
    dist_inside_px = cv2.distanceTransform(design, cv2.DIST_L2, 3)
    dist_outside_px = cv2.distanceTransform(1 - design, cv2.DIST_L2, 3)
    signed_px = dist_outside_px - dist_inside_px
    signed_um = signed_px.astype(np.float32) * float(pixel_size_um)

    edge_keep = edge > 0
    if exclusion_mask is not None:
        if exclusion_mask.shape != edge.shape:
            raise ValueError("exclusion_mask and edge_mask must have the same shape")
        edge_keep &= exclusion_mask == 0
    edge_values = signed_um[edge_keep]
    if edge_values.size == 0:
        summary = EdgeDistanceSummary(
            count=0,
            signed_mean_um=0.0,
            signed_median_um=0.0,
            mean_abs_um=0.0,
            median_abs_um=0.0,
            p95_abs_um=0.0,
            max_abs_um=0.0,
            inside_count=0,
            outside_count=0,
        )
        return EdgeDistanceResult(signed_distance_um=signed_um, summary=summary)

    abs_values = np.abs(edge_values)
    summary = EdgeDistanceSummary(
        count=int(edge_values.size),
        signed_mean_um=float(np.mean(edge_values)),
        signed_median_um=float(np.median(edge_values)),
        mean_abs_um=float(np.mean(abs_values)),
        median_abs_um=float(np.median(abs_values)),
        p95_abs_um=float(np.quantile(abs_values, 0.95)),
        max_abs_um=float(np.max(abs_values)),
        inside_count=int(np.sum(edge_values < 0.0)),
        outside_count=int(np.sum(edge_values > 0.0)),
    )
    return EdgeDistanceResult(signed_distance_um=signed_um, summary=summary)


def write_edge_distance_stats_csv(path: str | Path, summary: EdgeDistanceSummary) -> Path:
    """Write edge-distance summary metrics CSV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value", "unit"])
        writer.writerow(["count", f"{summary.count:d}", "pixels"])
        writer.writerow(["signed_mean", f"{summary.signed_mean_um:.8f}", "um"])
        writer.writerow(["signed_median", f"{summary.signed_median_um:.8f}", "um"])
        writer.writerow(["mean_abs", f"{summary.mean_abs_um:.8f}", "um"])
        writer.writerow(["median_abs", f"{summary.median_abs_um:.8f}", "um"])
        writer.writerow(["p95_abs", f"{summary.p95_abs_um:.8f}", "um"])
        writer.writerow(["max_abs", f"{summary.max_abs_um:.8f}", "um"])
        writer.writerow(["inside_count", f"{summary.inside_count:d}", "pixels"])
        writer.writerow(["outside_count", f"{summary.outside_count:d}", "pixels"])
    write_metrics_metadata(
        out,
        metric_scope="global",
        sign_conventions={
            "edge_bias_um": "positive=outside_design_negative=inside_design",
        },
    )
    return out


def render_edge_distance_map(
    signed_distance_um: np.ndarray,
    edge_mask: np.ndarray,
    clip_um: float = 0.5,
) -> np.ndarray:
    """Render colorized signed-distance map on edge pixels only."""
    if clip_um <= 0:
        raise ValueError("clip_um must be positive")

    if signed_distance_um.ndim != 2:
        raise ValueError("signed_distance_um must be 2D")
    edge = _as_binary_mask(edge_mask, name="edge_mask")
    if edge.shape != signed_distance_um.shape:
        raise ValueError("edge_mask and signed_distance_um must have the same shape")

    scaled = np.clip((signed_distance_um + clip_um) / (2.0 * clip_um), 0.0, 1.0)
    lut_input = np.round(scaled * 255.0).astype(np.uint8)
    heat = cv2.applyColorMap(lut_input, cv2.COLORMAP_TURBO)

    out = np.zeros((*edge.shape, 3), dtype=np.uint8)
    out[edge > 0] = heat[edge > 0]
    return out
