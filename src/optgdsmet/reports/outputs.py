"""Output artifact generation placeholders."""

from __future__ import annotations

from pathlib import Path

from optgdsmet.metrology.metrics import FabricationMetrics


def write_metrics_csv(path: Path, metrics: FabricationMetrics) -> None:
    """Write metric values to a CSV file."""
    raise NotImplementedError("CSV report writer is not implemented in scaffold.")


def write_overlay_image(path: Path) -> None:
    """Write a placeholder QC overlay image."""
    raise NotImplementedError("Overlay report writer is not implemented in scaffold.")
