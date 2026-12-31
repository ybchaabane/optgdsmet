"""Reproducible synthetic validation sweeps, sensitivity, and reports."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from optgdsmet.pipeline import AnalysisRequest, run_analysis
from optgdsmet.synth import SyntheticSpec, generate_synthetic_demo
from optgdsmet.validation.metrics import score_analysis_run
from optgdsmet.validation.uncertainty import (
    rasterization_floor,
    run_pixel_calibration_checks,
    summarize_uncertainty_sources,
)

Modality = Literal["sem", "phase"]
SuiteMode = Literal["smoke", "full"]

NOMINAL_SPEC = SyntheticSpec(
    seed=7,
    with_fiducials=True,
    with_landmarks=True,
    write_truth_masks=True,
)


@dataclass(frozen=True)
class ValidationCase:
    """One generated layout/image pair and the pipeline settings used to score it."""

    name: str
    family: str
    modality: Modality
    spec: SyntheticSpec
    factor: str = ""
    factor_value: str = ""


def _case(
    name: str,
    family: str,
    modality: Modality,
    spec: SyntheticSpec,
    factor: str = "",
    factor_value: str = "",
) -> ValidationCase:
    return ValidationCase(
        name=name,
        family=family,
        modality=modality,
        spec=spec,
        factor=factor,
        factor_value=factor_value,
    )


def smoke_cases() -> list[ValidationCase]:
    """Cheap cases used by CI and local smoke checks."""
    return [
        _case("smoke_sem_fid", "smoke", "sem", NOMINAL_SPEC),
        _case(
            "smoke_sem_nofid",
            "smoke",
            "sem",
            replace(NOMINAL_SPEC, with_fiducials=False),
        ),
    ]


def full_cases() -> list[ValidationCase]:
    """Documented sweep, sensitivity, repeatability, and failure cases."""
    cases = [
        _case("nominal_sem_fid", "nominal", "sem", NOMINAL_SPEC),
        _case("nominal_phase_fid", "nominal", "phase", NOMINAL_SPEC),
        _case(
            "nominal_sem_nofid",
            "nominal",
            "sem",
            replace(NOMINAL_SPEC, with_fiducials=False),
        ),
        _case(
            "nominal_phase_nofid",
            "nominal",
            "phase",
            replace(NOMINAL_SPEC, with_fiducials=False),
        ),
    ]

    sweeps: list[tuple[str, list[tuple[str, SyntheticSpec]]]] = [
        (
            "rotation_deg",
            [
                ("0.0", replace(NOMINAL_SPEC, sem_angle_deg=0.0, phase_angle_deg=0.0)),
                ("nominal", NOMINAL_SPEC),
                ("3.5", replace(NOMINAL_SPEC, sem_angle_deg=3.5, phase_angle_deg=3.5)),
            ],
        ),
        (
            "translation_px",
            [
                ("0,0", NOMINAL_SPEC),
                ("12,0", replace(NOMINAL_SPEC, translation_px=(12.0, 0.0))),
                ("0,12", replace(NOMINAL_SPEC, translation_px=(0.0, 12.0))),
            ],
        ),
        (
            "scale",
            [
                ("1.00", replace(NOMINAL_SPEC, scale=1.00)),
                ("1.04", NOMINAL_SPEC),
                ("1.08", replace(NOMINAL_SPEC, scale=1.08)),
            ],
        ),
        (
            "noise_sigma",
            [
                ("0", NOMINAL_SPEC),
                ("8", replace(NOMINAL_SPEC, noise_sigma=8.0)),
                ("16", replace(NOMINAL_SPEC, noise_sigma=16.0)),
            ],
        ),
        (
            "blur_sigma",
            [
                ("0", NOMINAL_SPEC),
                ("1.2", replace(NOMINAL_SPEC, blur_sigma=1.2)),
                ("2.4", replace(NOMINAL_SPEC, blur_sigma=2.4)),
            ],
        ),
        (
            "contrast",
            [
                ("1.00", NOMINAL_SPEC),
                ("0.75", replace(NOMINAL_SPEC, contrast=0.75)),
                ("0.55", replace(NOMINAL_SPEC, contrast=0.55)),
            ],
        ),
        (
            "bias_px",
            [
                ("-2", replace(NOMINAL_SPEC, bias_px=-2)),
                ("0", NOMINAL_SPEC),
                ("2", replace(NOMINAL_SPEC, bias_px=2)),
            ],
        ),
        (
            "missing_fiducials",
            [
                ("present", NOMINAL_SPEC),
                ("missing", replace(NOMINAL_SPEC, with_fiducials=False)),
            ],
        ),
    ]
    for factor, values in sweeps:
        for value, spec in values:
            for modality in ("sem", "phase"):
                cases.append(
                    _case(
                        f"sweep_{factor}_{value}_{modality}".replace(",", "_").replace(".", "p"),
                        "sweep",
                        modality,
                        spec,
                        factor=factor,
                        factor_value=value,
                    )
                )

    for seed in (7, 11, 19):
        spec = replace(NOMINAL_SPEC, seed=seed)
        cases.append(_case(f"repeat_sem_seed{seed}", "repeatability", "sem", spec, "seed", str(seed)))
        cases.append(
            _case(f"repeat_phase_seed{seed}", "repeatability", "phase", spec, "seed", str(seed))
        )

    failures = [
        ("fail_low_contrast", replace(NOMINAL_SPEC, contrast=0.40)),
        ("fail_heavy_blur", replace(NOMINAL_SPEC, blur_sigma=4.5)),
        ("fail_large_rotation", replace(NOMINAL_SPEC, sem_angle_deg=8.0, phase_angle_deg=8.0)),
        (
            "fail_nofid_noise",
            replace(NOMINAL_SPEC, with_fiducials=False, noise_sigma=18.0),
        ),
    ]
    for name, spec in failures:
        cases.append(_case(f"{name}_sem", "failure", "sem", spec))
        cases.append(_case(f"{name}_phase", "failure", "phase", spec))
    return cases


def _image_path(demo_dir: Path, modality: Modality) -> Path:
    return demo_dir / ("img_sem.png" if modality == "sem" else "img_phase.png")


def run_case(case: ValidationCase, out_root: Path) -> dict[str, Any]:
    """Generate one synthetic case, run the pipeline, and score it against truth."""
    case_dir = Path(out_root) / case.name
    demo_dir = case_dir / "demo"
    analysis_dir = case_dir / "analysis"
    record: dict[str, Any] = {
        "name": case.name,
        "family": case.family,
        "modality": case.modality,
        "factor": case.factor,
        "factor_value": case.factor_value,
        "spec": asdict(case.spec),
    }
    try:
        generate_synthetic_demo(demo_dir, spec=case.spec)
        run_analysis(
            AnalysisRequest(
                image=_image_path(demo_dir, case.modality),
                gds=demo_dir / "design.gds",
                config=demo_dir / "config.yaml",
                out=analysis_dir,
                enable_cd=case.family == "nominal",
            )
        )
        record.update(score_analysis_run(demo_dir, analysis_dir, case.modality))
    except Exception as exc:  # noqa: BLE001 - suite records pipeline failures
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
    record["demo_dir"] = str(demo_dir)
    record["analysis_dir"] = str(analysis_dir)
    return record


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys and key not in {"spec", "landmarks_detected_um", "landmark_missing"}:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in keys})


def _numeric(rows: list[dict[str, Any]], key: str) -> np.ndarray:
    values = []
    for row in rows:
        value = row.get(key)
        if value is None or value == "":
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(number):
            values.append(number)
    return np.asarray(values, dtype=np.float64)


def summarize_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Separate sensitivity, repeatability, and systematic bias. No uncertainty bounds."""
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    failed = [row["name"] for row in rows if row.get("status") != "ok"]
    nominal = [row for row in ok_rows if row.get("family") == "nominal"]
    repeats = [row for row in ok_rows if row.get("family") == "repeatability"]

    def _bias(metric: str) -> dict[str, float | None]:
        values = _numeric(nominal, metric)
        if values.size == 0:
            return {"mean": None, "n": 0}
        return {"mean": float(np.mean(values)), "n": int(values.size)}

    def _repeat(metric: str) -> dict[str, float | None]:
        values = _numeric(repeats, metric)
        if values.size == 0:
            return {"std": None, "n": 0}
        std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
        return {"std": std, "n": int(values.size)}

    sensitivity: dict[str, dict[str, float | None]] = {}
    for factor in sorted({str(row.get("factor")) for row in ok_rows if row.get("family") == "sweep"}):
        factor_rows = [
            row
            for row in ok_rows
            if row.get("family") == "sweep" and row.get("factor") == factor
        ]
        pose = _numeric(factor_rows, "pose_rms_um")
        process = _numeric(factor_rows, "process_iou")
        device = _numeric(factor_rows, "device_iou")
        edge = _numeric(factor_rows, "edge_bias_median_um")
        sensitivity[factor] = {
            "pose_rms_range_um": None if pose.size == 0 else float(np.max(pose) - np.min(pose)),
            "process_iou_range": (
                None if process.size == 0 else float(np.max(process) - np.min(process))
            ),
            "device_iou_range": None if device.size == 0 else float(np.max(device) - np.min(device)),
            "edge_bias_median_range_um": (
                None if edge.size == 0 else float(np.max(edge) - np.min(edge))
            ),
            "n": int(len(factor_rows)),
        }

    return {
        "n_cases": len(rows),
        "n_ok": len(ok_rows),
        "failed_cases": failed,
        "systematic_bias": {
            "pose_rms_um": _bias("pose_rms_um"),
            "landmark_rms_um": _bias("landmark_rms_um"),
            "process_iou": _bias("process_iou"),
            "device_iou": _bias("device_iou"),
            "edge_bias_median_um": _bias("edge_bias_median_um"),
            "heldout_right_median_um": _bias("heldout_right_median_um"),
            "split_fit_right_median_um": _bias("split_fit_right_median_um"),
        },
        "repeatability": {
            "pose_rms_um": _repeat("pose_rms_um"),
            "landmark_rms_um": _repeat("landmark_rms_um"),
            "process_iou": _repeat("process_iou"),
            "device_iou": _repeat("device_iou"),
            "edge_bias_median_um": _repeat("edge_bias_median_um"),
        },
        "sensitivity": sensitivity,
        "notes": [
            "These numbers are synthetic checks against generator truth.",
            "They are not experimental accuracy and they are not calibrated uncertainty bounds.",
            "Overlay residual is not independent when contour refinement used the same design contours.",
            "Pose error, unused landmarks, and the left-fit / right-score contour check are the independent registration scores.",
        ],
    }


def _plot_sweeps(rows: list[dict[str, Any]], out_dir: Path) -> list[str]:
    written: list[str] = []
    sweep_rows = [row for row in rows if row.get("family") == "sweep" and row.get("status") == "ok"]
    factors = sorted({str(row.get("factor")) for row in sweep_rows})
    for factor in factors:
        fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4), constrained_layout=True)
        for modality, marker in (("sem", "o"), ("phase", "s")):
            subset = [
                row
                for row in sweep_rows
                if row.get("factor") == factor and row.get("modality") == modality
            ]
            labels = [str(row.get("factor_value")) for row in subset]
            axes[0].plot(
                labels, [row.get("pose_rms_um") for row in subset], marker=marker, label=modality
            )
            axes[1].plot(
                labels, [row.get("device_iou") for row in subset], marker=marker, label=modality
            )
            axes[2].plot(
                labels,
                [row.get("edge_bias_median_um") for row in subset],
                marker=marker,
                label=modality,
            )
        axes[0].set_title(f"{factor}: pose RMS")
        axes[0].set_ylabel("µm")
        axes[1].set_title(f"{factor}: device IoU")
        axes[1].set_ylabel("IoU")
        axes[2].set_title(f"{factor}: edge-bias median")
        axes[2].set_ylabel("µm")
        for axis in axes:
            axis.grid(True, alpha=0.3)
            axis.legend()
        path = out_dir / f"sweep_{factor}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        written.append(path.name)
    return written


def write_suite_report(rows: list[dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    """Write CSV, JSON summary, and sweep plots from suite records."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = out_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    summary = summarize_results(rows)
    (out_dir / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_csv(out_dir / "results.csv", rows)
    summary["figures"] = _plot_sweeps(rows, figures)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def lock_acceptance(rows: list[dict[str, Any]], margin_frac: float = 0.15) -> dict[str, Any]:
    """Lock nominal acceptance limits from measured values plus a small margin."""
    nominal = [row for row in rows if row.get("family") == "nominal" and row.get("status") == "ok"]
    pose = _numeric(nominal, "pose_rms_um")
    landmark = _numeric(nominal, "landmark_rms_um")
    process = _numeric(nominal, "process_iou")
    heldout = _numeric(nominal, "heldout_right_median_um")
    split = _numeric(nominal, "split_fit_right_median_um")
    if pose.size == 0 or process.size == 0:
        raise ValueError("nominal results are required before locking acceptance limits")

    def _upper(values: np.ndarray) -> float | None:
        if values.size == 0:
            return None
        peak = float(np.max(values))
        return peak + max(0.02, margin_frac * peak)

    def _lower(values: np.ndarray) -> float | None:
        if values.size == 0:
            return None
        floor = float(np.min(values))
        return max(0.0, floor - max(0.02, margin_frac * floor))

    return {
        "source": "nominal synthetic cases plus a small margin",
        "margin_frac": margin_frac,
        "pose_rms_um_max": _upper(pose),
        "landmark_rms_um_max": _upper(landmark),
        "heldout_right_median_um_max": _upper(heldout),
        "split_fit_right_median_um_max": _upper(split),
        "process_iou_min": _lower(process),
        "notes": [
            "Limits apply to synthetic nominal cases only.",
            "They are not experimental accuracy specifications.",
            "They are not calibrated measurement-uncertainty bounds.",
        ],
    }


def run_validation_suite(out_dir: Path, mode: SuiteMode = "full") -> dict[str, Any]:
    """Run the smoke or full synthetic validation suite."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = smoke_cases() if mode == "smoke" else full_cases()
    cache: dict[tuple[str, SyntheticSpec], dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for case in cases:
        key = (case.modality, case.spec)
        if key in cache:
            reused = dict(cache[key])
            reused.update(
                {
                    "name": case.name,
                    "family": case.family,
                    "modality": case.modality,
                    "factor": case.factor,
                    "factor_value": case.factor_value,
                    "spec": asdict(case.spec),
                    "reused_from": cache[key]["name"],
                }
            )
            rows.append(reused)
            continue
        record = run_case(case, out_dir / "cases")
        cache[key] = record
        rows.append(record)
    summary = write_suite_report(rows, out_dir)
    if mode == "full":
        acceptance = lock_acceptance(rows)
        (out_dir / "acceptance.json").write_text(
            json.dumps(acceptance, indent=2) + "\n", encoding="utf-8"
        )
        summary["acceptance"] = acceptance
        pixel_rows = run_pixel_calibration_checks(out_dir / "uncertainty")
        (out_dir / "uncertainty_pixel.json").write_text(
            json.dumps(pixel_rows, indent=2), encoding="utf-8"
        )
        nominal_sem = next(row for row in rows if row.get("name") == "nominal_sem_fid")
        raster_floor = rasterization_floor(
            Path(nominal_sem["demo_dir"]),
            float(nominal_sem["analysis_pixel_size_um"]),
        )
        uncertainty = summarize_uncertainty_sources(rows, pixel_rows, raster_floor)
        (out_dir / "uncertainty.json").write_text(
            json.dumps(uncertainty, indent=2), encoding="utf-8"
        )
        summary["uncertainty"] = uncertainty
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
