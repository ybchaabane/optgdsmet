"""Metric computation placeholders."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FabricationMetrics:
    """Summary metrics for one aligned sample."""

    cd_bias_nm: float
    gap_bias_nm: float
    corner_rounding_proxy_nm: float
    global_best_fit_bias_nm: float


def compute_metrics() -> FabricationMetrics:
    """Compute fabrication metrics from aligned geometry."""
    raise NotImplementedError("Metrology is not implemented in scaffold.")
