# Synthetic validation

This folder holds a representative subset from one full run of the synthetic validation suite. The numbers are checks against generator truth. They are not experimental accuracy, and they are not calibrated measurement-uncertainty bounds.

Reproduce the suite with:

```bash
uv sync --extra dev --extra synth
uv run python scripts/run_validation.py --mode full --out out/validation_full
```

Routine CI runs the metric unit tests. The full sweep stays out of CI. A two-case smoke suite is available when the synth extra is installed:

```bash
uv run python scripts/run_validation.py --mode smoke --out out/validation_smoke
```

## What is scored

The production pipeline is left unchanged. Each case writes a synthetic GDS, SEM or phase-contrast image, and truth artifacts, then runs `optgdsmet run`.

Independent registration checks:

- **Pose RMS** compares the estimated pixel-to-GDS transform with the generator transform on a held-out image grid.
- **Unused landmarks** are four square marks that the production fiducial detector does not use. They are scored on the full warped image.
- **Held-out contours** score overlay residual on the left and right halves of the layout. A validation-only split fit registers from the left half and scores the right half.

Overlay residual from the production run is reported, and labeled as not independent when contour refinement used the same design contours.

Geometry reconstruction compares the extracted printed mask with the synthetic process mask on the device interior. Design IoU is kept separate.

The suite also records one-factor sweeps, seed-to-seed repeatability, and representative degraded cases. Sensitivity, repeatability, and systematic bias are reported separately.

## Locked nominal limits

These limits were locked from the nominal cases in this run, plus a 15% margin with a 0.02 floor. They apply only to the synthetic nominal cases.

| Score | Limit |
| --- | --- |
| Pose RMS | ≤ 0.199 µm |
| Unused-landmark RMS | ≤ 0.240 µm |
| Held-out right overlay median | ≤ 0.093 µm |
| Device process IoU | ≥ 0.490 |

See [acceptance.json](acceptance.json).

## Results from this run

All 60 documented cases completed the pipeline.

| Quantity | Value |
| --- | --- |
| Nominal pose RMS, mean | 0.152 µm |
| Repeatability pose RMS, std | 0.010 µm |
| Nominal unused-landmark RMS, mean | 0.157 µm |
| Nominal device process IoU, mean | 0.589 |
| Nominal held-out right overlay median, mean | 0.018 µm |

Blur is the strongest pose-sensitivity factor in this suite. Fabrication bias moves process IoU more than it moves pose. On SEM, the unused-landmark detector has a floor of about 0.32 µm even when the generator transform is used, because the rendered square edges are shaded. Landmark RMS therefore includes detector error as well as pose error.

Representative overlays:

![Nominal synthetic SEM overlay](figures/nominal_sem_overlay.png)

![Nominal synthetic phase-contrast overlay](figures/nominal_phase_overlay.png)

Degraded cases that still completed:

![Heavy SEM blur](figures/fail_heavy_blur_sem_overlay.png)

Heavy SEM blur raised pose RMS to 0.410 µm and dropped one unused landmark.

![No-fiducial SEM with high noise](figures/fail_nofid_noise_sem_overlay.png)

No-fiducial SEM with high noise kept a low overlay residual, while unused-landmark RMS rose to 3.53 µm after one mark was missed. Overlay residual alone would have missed that failure.

Sweep plots are in [figures](figures/). Case-level scores are in [results.csv](results.csv) and [summary.json](summary.json).
