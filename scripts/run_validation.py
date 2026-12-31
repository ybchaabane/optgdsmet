#!/usr/bin/env python3
"""Run the synthetic validation suite and write quantitative reports."""

from __future__ import annotations

import argparse
from pathlib import Path

from optgdsmet.validation.suite import run_validation_suite


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("out/validation"))
    parser.add_argument("--mode", choices=("smoke", "full"), default="full")
    args = parser.parse_args()
    summary = run_validation_suite(args.out, mode=args.mode)
    print(f"Wrote validation report to {args.out}")
    print(f"Cases ok: {summary['n_ok']} / {summary['n_cases']}")
    if summary["failed_cases"]:
        print("Failed cases:", ", ".join(summary["failed_cases"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
