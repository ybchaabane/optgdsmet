"""Minimal CLI behavior tests."""

from __future__ import annotations

import pytest

from optgdsmet.cli.main import build_parser


def test_cli_has_run_and_spec_commands() -> None:
    """Parser exposes expected subcommands."""
    parser = build_parser()
    subparsers = next(action for action in parser._actions if action.dest == "command")
    assert {
        "run",
        "spec",
        "gds-rasterize",
        "detect-fiducials",
        "register",
        "qc-report",
        "extract-printed-gds",
        "gds-compare",
        "measure-cd",
    }.issubset(subparsers.choices.keys())


def test_help_exits_cleanly() -> None:
    """Requesting help should exit with code 0."""
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--help"])
    assert exc_info.value.code == 0


def test_run_parser_accepts_manual_fiducials_px() -> None:
    """Run command accepts optional manual fiducials CSV override."""
    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "--image",
            "img.tif",
            "--gds",
            "design.gds",
            "--config",
            "config.yaml",
            "--out",
            "out/run",
            "--fiducials-px",
            "fiducials_px.csv",
        ]
    )
    assert str(args.fiducials_px).endswith("fiducials_px.csv")
