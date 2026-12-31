"""Cheap synthetic validation smoke checks. Full sweeps stay out of routine CI."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("gdsfactory")

from optgdsmet.validation.suite import run_validation_suite  # noqa: E402


def test_validation_smoke_suite_scores_nominal_cases(tmp_path: Path) -> None:
    summary = run_validation_suite(tmp_path / "validation_smoke", mode="smoke")
    assert summary["n_cases"] == 2
    assert summary["n_ok"] == 2
    assert summary["failed_cases"] == []
