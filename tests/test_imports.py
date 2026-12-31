"""Import smoke tests for package layout."""

from __future__ import annotations

import importlib

MODULES = [
    "optgdsmet",
    "optgdsmet.config",
    "optgdsmet.cli.main",
    "optgdsmet.io.files",
    "optgdsmet.gds.layout",
    "optgdsmet.gds.rasterize",
    "optgdsmet.vision.microscope",
    "optgdsmet.vision.fiducials",
    "optgdsmet.vision.synthetic",
    "optgdsmet.synth",
    "optgdsmet.pipeline",
    "optgdsmet.registration.alignment",
    "optgdsmet.registration.contour",
    "optgdsmet.registration.quality",
    "optgdsmet.metrology.metrics",
    "optgdsmet.metrology.fab_rules",
    "optgdsmet.metrology.gds_compare",
    "optgdsmet.metrology.edge_cd",
    "optgdsmet.metrology.printed",
    "optgdsmet.reports.annotate",
    "optgdsmet.reports.outputs",
    "optgdsmet.reports.qc",
]


def test_modules_import() -> None:
    """All scaffold modules should import."""
    for module in MODULES:
        importlib.import_module(module)
