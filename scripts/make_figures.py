#!/usr/bin/env python3
"""Build publication figures and a representative report subset from pipeline outputs."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
FIGURES = REPO_ROOT / "docs" / "figures"
REPORTS = REPO_ROOT / "docs" / "reports"

RUNS = {
    "lab_sem": REPO_ROOT / "out" / "lab_sem_demo",
    "lab_opt": REPO_ROOT / "out" / "lab_opt_demo",
    "synth_sem": REPO_ROOT / "out" / "synth_sem_demo",
    "synth_phase": REPO_ROOT / "out" / "synth_phase_demo",
    "synth_nofid": REPO_ROOT / "out" / "synth_nofid_demo",
}

FIGURE_COPIES = (
    ("lab_sem", "qc/qc_overlay.png", "sem_overlay.png"),
    ("lab_sem", "registration/image_fiducials_debug.png", "sem_fiducials.png"),
    ("lab_sem", "debug/gds_fiducials_auto.png", "gds_fiducials.png"),
    ("lab_sem", "metrology/gds_edges_overlay.png", "sem_edge_overlay.png"),
    ("lab_sem", "metrology/edge_distance_map.png", "sem_edge_distance.png"),
    ("lab_sem", "metrology/printed_mask.png", "sem_printed_mask.png"),
    ("lab_sem", "metrology/cd_debug.png", "sem_cd_debug.png"),
    ("lab_sem", "metrology/local_cd_bias_map.png", "sem_local_cd_bias.png"),
    ("lab_sem", "metrology/local_edge_bias_map.png", "sem_local_edge_bias.png"),
    ("lab_opt", "qc/qc_overlay.png", "optical_overlay.png"),
    ("lab_opt", "registration/image_fiducials_debug.png", "optical_fiducials.png"),
    ("synth_sem", "qc/qc_overlay.png", "synth_overlay.png"),
    ("synth_sem", "registration/image_fiducials_debug.png", "synth_fiducials.png"),
    ("synth_sem", "metrology/printed_mask.png", "synth_printed_mask.png"),
    ("synth_phase", "qc/qc_overlay.png", "synth_phase_overlay.png"),
    ("synth_nofid", "qc/qc_overlay.png", "synth_nofid_overlay.png"),
)

REPORT_FILES = (
    "qc/qc_overlay.png",
    "metrics_summary.csv",
    "loop_handoff.json",
    "metrology/compare/compare_metrics.csv",
    "registration/transform.json",
)

REPORT_RUNS = {
    "experimental_sem": "lab_sem",
    "experimental_optical": "lab_opt",
    "synthetic_sem": "synth_sem",
    "synthetic_phase": "synth_phase",
}

PUBLIC_INPUT_REWRITES = {
    "experimental_sem": {
        "image": "laboratory SEM image (not redistributed)",
        "gds": "laboratory layout (not redistributed)",
        "config": "laboratory config (not redistributed)",
    },
    "experimental_optical": {
        "image": "laboratory optical image (not redistributed)",
        "gds": "laboratory layout (not redistributed)",
        "config": "laboratory config (not redistributed)",
    },
}


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing pipeline output: {path}")
    return path


def _read_metrics(run_dir: Path) -> dict[str, str]:
    metrics: dict[str, str] = {}
    with (run_dir / "metrics_summary.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            metrics[row["metric_name"]] = row["value"]
    transform = json.loads(
        (run_dir / "registration" / "transform.json").read_text(encoding="utf-8")
    )
    metrics["overlay_median_edge_residual_um"] = str(transform["overlay_median_edge_residual_um"])
    metrics["overlay_p95_edge_residual_um"] = str(transform["overlay_p95_edge_residual_um"])
    return metrics


def _fmt(value: str, digits: int = 3) -> str:
    number = float(value)
    if abs(number) >= 0.1:
        return f"{number:.{digits}f}"
    return f"{number:.3f}"


def copy_figures() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for run_key, relative, dest_name in FIGURE_COPIES:
        src = _require(RUNS[run_key] / relative)
        shutil.copy2(src, FIGURES / dest_name)


def copy_reports() -> None:
    if REPORTS.exists():
        shutil.rmtree(REPORTS)
    REPORTS.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, str]] = []
    for report_name, run_key in REPORT_RUNS.items():
        run_dir = RUNS[run_key]
        dest = REPORTS / report_name
        dest.mkdir(parents=True, exist_ok=True)
        for relative in REPORT_FILES:
            src = run_dir / relative
            if src.exists():
                target = dest / Path(relative).name
                shutil.copy2(src, target)
                if target.name == "loop_handoff.json" and report_name in PUBLIC_INPUT_REWRITES:
                    payload = json.loads(target.read_text(encoding="utf-8"))
                    payload["inputs"] = PUBLIC_INPUT_REWRITES[report_name]
                    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        metrics = _read_metrics(run_dir)
        summary_rows.append(
            {
                "report": report_name,
                "overlay_median_um": metrics["overlay_median_edge_residual_um"],
                "overlay_p95_um": metrics["overlay_p95_edge_residual_um"],
                "iou": metrics.get("iou", ""),
                "cd_bias_median_um": metrics.get("cd_bias_median_um", ""),
            }
        )
    with (REPORTS / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "report",
                "overlay_median_um",
                "overlay_p95_um",
                "iou",
                "cd_bias_median_um",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)
    (REPORTS / "README.md").write_text(
        """# Representative reports

These files are copied from actual pipeline runs. They are a subset of each run, not a full output tree.

| Directory | Source | Evidence class |
| --- | --- | --- |
| `experimental_sem/` | Laboratory SEM image aligned to the fabricated layout | Experimentally demonstrated |
| `experimental_optical/` | Laboratory optical image of the same structure | Experimentally demonstrated |
| `synthetic_sem/` | Public synthetic SEM demo | Synthetically validated |
| `synthetic_phase/` | Public synthetic phase-contrast demo | Synthetically validated |

Each directory contains the review overlay, `metrics_summary.csv`, `loop_handoff.json`, compare metrics, and the registration transform.

Regenerate the public synthetic reports with:

```bash
uv run optgdsmet run \\
  --image examples/synthetic/img_sem.png \\
  --gds examples/synthetic/design.gds \\
  --config examples/synthetic/config.yaml \\
  --out out/synth_sem_demo \\
  --enable-cd
```

The experimental reports come from private lab inputs. The raw images and layout are not redistributed.
""",
        encoding="utf-8",
    )


def _load_rgb(path: Path) -> np.ndarray:
    image = plt.imread(path)
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    if image.shape[-1] == 4:
        image = image[..., :3]
    if image.dtype != np.uint8 and float(np.max(image)) <= 1.0:
        image = (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    return image


def compose_hero() -> None:
    panels = (
        (FIGURES / "sem_overlay.png", "Experimental SEM"),
        (FIGURES / "optical_overlay.png", "Experimental optical"),
        (FIGURES / "synth_overlay.png", "Synthetic SEM demo"),
        (FIGURES / "synth_phase_overlay.png", "Synthetic phase-contrast demo"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.4), dpi=160)
    for axis, (path, title) in zip(axes.ravel(), panels, strict=True):
        axis.imshow(_load_rgb(_require(path)))
        axis.set_title(title, fontsize=11, pad=6)
        axis.set_axis_off()
    fig.tight_layout(pad=0.6)
    fig.savefig(FIGURES / "hero_comparison.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_metrics_note() -> None:
    lines = [
        "# Figure metrics",
        "",
        "Numbers below are copied from the pipeline runs used to build `docs/figures`.",
        "",
    ]
    labels = {
        "lab_sem": "Experimental SEM",
        "lab_opt": "Experimental optical",
        "synth_sem": "Synthetic SEM",
        "synth_phase": "Synthetic phase-contrast",
        "synth_nofid": "Synthetic SEM, no fiducials",
    }
    for key, label in labels.items():
        metrics = _read_metrics(RUNS[key])
        lines.append(
            f"- {label}: overlay {_fmt(metrics['overlay_median_edge_residual_um'])} µm, "
            f"device IoU {_fmt(metrics['iou'])}, "
            f"CD bias median {_fmt(metrics['cd_bias_median_um'])} µm"
        )
    lines.append(
        "- Synthetic overlay medians of 0.000 µm are production scores after contour refinement. "
        "They are not independent registration checks."
    )
    (FIGURES / "metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    for run_dir in RUNS.values():
        _require(run_dir / "qc" / "qc_overlay.png")
    copy_figures()
    copy_reports()
    compose_hero()
    write_metrics_note()
    print(f"Wrote figures to {FIGURES}")
    print(f"Wrote reports to {REPORTS}")


if __name__ == "__main__":
    main()
