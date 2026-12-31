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
- **Held-out contours** score overlay residual on the left and right halves of the layout. A validation-only split fit registers from the left half and scores the right half. That fit starts from a fiducial-only affine when marks are present, otherwise from coarse contour initialization. It does not reuse the production refined transform.

Overlay residual from the production run is reported, and labeled as not independent when contour refinement used the same design contours.

Geometry reconstruction compares the extracted printed mask with the synthetic process mask on the device interior. Pipeline device IoU and edge-bias median are recorded on every case. CD runs only on the four nominal cases.

The suite also records one-factor sweeps, including missing fiducials, seed-to-seed repeatability, and representative degraded cases. Sensitivity, repeatability, and systematic bias are reported separately.

## Locked nominal limits

These limits were locked from the nominal cases in this run, plus a 15% margin with a 0.02 floor. They apply only to the synthetic nominal cases.

| Score | Limit |
| --- | --- |
| Pose RMS | ≤ 0.199 µm |
| Unused-landmark RMS | ≤ 0.240 µm |
| Held-out right overlay median | ≤ 0.093 µm |
| Independent split-fit right overlay median | ≤ 0.327 µm |
| Device process IoU | ≥ 0.490 |

See [acceptance.json](acceptance.json).

## Results from this run

All 64 documented cases completed the pipeline.

| Quantity | Value |
| --- | --- |
| Nominal pose RMS, mean | 0.152 µm |
| Repeatability pose RMS, std | 0.010 µm |
| Nominal unused-landmark RMS, mean | 0.157 µm |
| Nominal device process IoU, mean | 0.589 |
| Nominal pipeline device IoU, mean | 0.376 |
| Nominal edge-bias median, mean | 6.71 µm |
| Nominal independent split-fit right overlay median, mean | 0.152 µm |
| Nominal SEM CD bias median | −1.329 µm |
| Nominal phase CD bias median | −2.888 µm |

CD sampling looks for straight sites, so the freeform CD numbers are reported as a limitation of that metric on this layout. Device IoU and process IoU stay well below 1 because printed-mask extraction fills narrow gaps.

Blur is the strongest pose-sensitivity factor in this suite. Fabrication bias moves process IoU more than it moves pose. Missing fiducials raise SEM pose RMS from 0.130 µm to 0.173 µm. Noise moves edge bias more than pose.

## Uncertainty sources

These are bounded synthetic checks, not a calibrated uncertainty budget. Details are in [uncertainty.json](uncertainty.json).

| Source | Check | Finding |
| --- | --- | --- |
| Pixel calibration | Nominal SEM rerun with config pixel size scaled by 0.95 and 1.05 | Pose RMS stayed near 0.130 µm. Device IoU stayed near the unperturbed SEM value. |
| Registration | Nominal pose RMS against the generator transform | Mean pose RMS is 0.152 µm. The independent split-fit right overlay median is 0.152 µm. |
| Segmentation | Printed mask versus synthetic process mask | Mean process IoU is 0.589. Extraction fills narrow freeform gaps. |
| Edge localization | Overlay p95 and unused-landmark detector floor | Mean overlay p95 is 0.145 µm. The SEM landmark detector floor is about 0.32 µm. |
| Image noise | `noise_sigma` sweep at 0, 8, and 16 | Pose RMS moved by less than 0.04 µm. Edge-bias median moved much more. |
| Rasterization | Generator design mask versus analysis-grid design raster | Truth-mask versus analysis-design IoU is 0.923 because the two grids use different pitches. |

## Gallery

![Nominal synthetic SEM overlay](figures/nominal_sem_overlay.png)

![Nominal synthetic phase-contrast overlay](figures/nominal_phase_overlay.png)

![Heavy SEM blur](figures/fail_heavy_blur_sem_overlay.png)

Heavy SEM blur raised pose RMS to 0.410 µm and dropped one unused landmark.

![No-fiducial SEM with high noise](figures/fail_nofid_noise_sem_overlay.png)

No-fiducial SEM with high noise kept a low overlay residual, while unused-landmark RMS rose to 3.53 µm after one mark was missed.

Sweep plots are in [figures](figures/). Case-level scores are in [results.csv](results.csv) and [summary.json](summary.json).
