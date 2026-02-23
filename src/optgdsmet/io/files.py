"""Generic file handling utilities."""

from __future__ import annotations

from pathlib import Path


def ensure_parent(path: Path) -> None:
    """Create parent directory for a path if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
