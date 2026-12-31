"""optgdsmet package."""

from __future__ import annotations

from typing import Any

__all__ = ["AnalysisRequest", "AnalysisResult", "__version__", "run_analysis"]
__version__ = "0.1.0"


def __getattr__(name: str) -> Any:
    if name in {"AnalysisRequest", "AnalysisResult", "run_analysis"}:
        from optgdsmet import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
