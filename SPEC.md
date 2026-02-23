# optgdsmet Specification

## 1. Goal

Build a deterministic Python pipeline that:
- aligns optical microscope images to a GDS layout using cross-in-box fiducials,
- compares manufactured geometry against design intent,
- emits quality-control overlays and CSV metrology reports.

No machine learning is used in the initial implementation.

## 2. Inputs

Required runtime inputs:
- `--image`: microscope image file (`.png`, `.tif`, etc.).
- `--gds`: source GDS file containing device geometry and alignment marks.
- `--fiducials-gds`: nominal fiducial coordinates in GDS microns.
- `--config`: pipeline config file (includes `pixel_size_nm_per_px` and fiducial detection settings).
- `--out`: output directory.

Fiducials CSV schema (minimum):
- `id`
- `image_x_px`, `image_y_px`
- `layout_x_um`, `layout_y_um`

## 3. Outputs

Primary outputs:
- QC overlay image(s): registered design geometry over microscope image.
- CSV metrics with at least:
  - `cd_bias_nm`
  - `gap_bias_nm`
  - `corner_rounding_proxy_nm`
  - `global_best_fit_bias_nm` (from XOR minimization)

Optional intermediate outputs:
- binarized masks,
- detected/loaded fiducials,
- transform matrix and residuals.

## 4. Deterministic Pipeline Plan

1. Load image and preprocess with fixed, documented operations.
2. Load and flatten target GDS layers into polygons.
3. Convert layout units to a raster grid using `pixel_size_nm_per_px`.
4. Determine registration transform from fiducials (initially from CSV).
5. Warp image-space mask into layout-space frame.
6. Compute metrology metrics:
   - CD bias,
   - gap bias,
   - corner rounding proxy,
   - global best-fit scalar bias via XOR-area minimization.
7. Generate reports (CSV + overlay PNG).

## 5. Package Layout

- `optgdsmet/io`: file I/O helpers.
- `optgdsmet/gds`: GDS loading and geometry extraction.
- `optgdsmet/vision`: microscopy image handling.
- `optgdsmet/registration`: transform estimation and warping.
- `optgdsmet/metrology`: metric computations.
- `optgdsmet/reports`: CSV and overlay output writers.
- `optgdsmet/cli`: command-line interface.

## 6. CLI Contract

Top-level module invocation:

```bash
python -m optgdsmet --help
```

Planned command:

```bash
python -m optgdsmet run \
  --image <path> \
  --gds <path> \
  --fiducials-gds <path> \
  --config <path> \
  --out <dir>
```

Current status: implemented end-to-end command orchestrating detection, registration, QC report, optional printed extraction, GDS compare, and optional CD/gap metrology.

## 7. Quality Gates

Definition-of-done checks for scaffold stage:
- `python -m optgdsmet --help` works after install.
- `pytest` runs and passes minimal placeholder tests.
- Lint/format configuration exists for Ruff and Black.

## 8. How To Interpret Outputs

- `transform.json`: affine mapping from image pixels to GDS microns. Check `rms_um` and `inlier_count` for registration quality.
- `residuals.csv` and `residuals_quiver.png`: fiducial-by-fiducial alignment error. Large residual vectors indicate bad matches or local distortion.
- `qc_report.html`: four-panel visual QC; verify feature overlap and any systematic shift/rotation.
- `printed_from_image.gds`: prototype extracted manufactured geometry from warped imagery (threshold/cleanup based, not final production metrology).
- `compare/metrics.csv`: XOR area and best-fit global bias from design-vs-printed comparison. Lower XOR and stable bias indicate better process match.
- `cd_metrics.csv`: per-feature width statistics and optional gap metrics. Use `bias_um` and `std_um` to track process shift and variability.
