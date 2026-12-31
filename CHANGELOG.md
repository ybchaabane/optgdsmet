# Changelog

## Unreleased

- Add a synthetic validation suite with pose, unused-landmark, and held-out contour checks, plus documented sweeps, repeatability, and degraded cases.
- Record pipeline device IoU and edge bias on every validation case, run CD on the nominal cases, and add bounded checks for pixel calibration, registration, segmentation, edge localization, noise, and rasterization.
- Copy `corner_rounding_proxy_mean_um` from GDS compare into `metrics_summary.csv` and `loop_handoff.json`.
- Score ECC overlay with the same fiducial exclusion used before refinement.
- Install the synth extra in CI, and document that a synthetic overlay median of 0.000 µm is not an independent registration check.

## 0.1.0 — 2026-12-31

First public release of optgdsmet.

- Align SEM or optical microscope images to GDS, with fiducials as a coarse helper and contour registration when marks are missing or weak.
- Compare printed geometry with the design and write overlay, XOR/IoU, optional CD/gap metrics, fab-rule min thickness/gap/radius, and `loop_handoff.json`.
- Crop fiducial boxes out of collective device scores, including CD and gap medians, and keep the marks as separate control measurements.
- Put a scale bar, color key, and summary metrics under review images.
- Include a synthetic SEM / phase-contrast demo, a stepwise GUI, and derived experimental overlays from laboratory images. Raw laboratory images and the corresponding layout are not redistributed.
