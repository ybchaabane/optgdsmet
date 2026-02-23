"""Versioned metadata helpers for metric artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from optgdsmet import __version__

SCHEMA_VERSION = "1.0.0"


def write_metrics_metadata(
    output_path: str | Path,
    *,
    metric_scope: str,
    coordinate_frame: str = "warped_gds_frame",
    sign_conventions: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write sidecar metadata for a metric output artifact."""
    out = Path(output_path)
    meta_path = out.with_suffix(out.suffix + ".meta.json")
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "pipeline_version": __version__,
        "metric_scope": metric_scope,
        "coordinate_frame": coordinate_frame,
        "output_path": out.name,
    }
    if sign_conventions:
        payload["sign_conventions"] = sign_conventions
    if extra:
        payload.update(extra)
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return meta_path
