# optgdsmet

Deterministic compare step for a design → fabrication → image → metrology loop. It aligns optical/SEM microscope images to GDS layouts, compares fabricated geometry against the design, and writes a stable `loop_handoff.json` for the next stage.

See [SPEC.md](SPEC.md) for the full pipeline specification, metrics definitions, and output directory documentation. License: Apache-2.0. Citation metadata is in [CITATION.cff](CITATION.cff).

## Quickstart

1. Install dependencies:

```bash
uv sync --extra dev
```

Optional extras: `gui` for the Dash app, `synth` for gdsfactory-based synthetic layouts.

2. Show CLI help:

```bash
uv run python -m optgdsmet --help
```

3. Run the full end-to-end pipeline (fiducials auto-detected from GDS):

```bash
uv run python -m optgdsmet run \
  --image examples/img_001.tif \
  --gds examples/design.gds \
  --config examples/config.yaml \
  --out out/run1 \
  --enable-cd
```

Or provide manual/GUI-adjusted image fiducials to bypass auto detection in `run`:

```bash
uv run python -m optgdsmet run \
  --image examples/img_001.tif \
  --gds examples/design.gds \
  --fiducials-px out/manual_fiducials_px.csv \
  --config examples/config.yaml \
  --out out/run1
```

Or provide explicit nominal GDS fiducial positions (must match the coordinate frame of `design.gds`):

```bash
uv run python -m optgdsmet run \
  --image examples/img_001.tif \
  --gds examples/design.gds \
  --fiducials-gds examples/fiducials_gds.csv \
  --config examples/config.yaml \
  --out out/run1
```

Generate a paired synthetic GDS plus SEM and phase-contrast images:

```bash
uv sync --extra synth
uv run python -m optgdsmet generate-synthetic --out out/synthetic
uv run python -m optgdsmet run \
  --image out/synthetic/img_sem.png \
  --gds out/synthetic/design.gds \
  --config out/synthetic/config.yaml \
  --out out/synthetic_run \
  --enable-cd
```

Use `--no-fiducials` to write a layout intended for fiducial-free registration. The phase-contrast companion image is `out/synthetic/img_phase.png`.

`run` uses fiducials as a coarse helper when at least three marks are available, then contour-refines the pose if the overlay improves. If fewer than three fiducials are present, registration falls back to directionality/contour matching.

## Output Directory Layout

A successful run produces four subdirectories plus three top-level summary files:

```
out/run1/
├── debug/                          ← GDS rasterization, preprocessed images, fiducial overlays
│   ├── gds_ingested.png
│   ├── gds_ingested_with_fiducials.png
│   ├── fiducials_annot.png
│   ├── image_preprocessed.png
│   └── image_overlay_preprocessed.png
│
├── registration/                   ← affine transform, residuals, warped images
│   ├── transform.json
│   ├── transform_full.json
│   ├── residuals.csv
│   ├── residuals_quiver.png
│   ├── fiducials_px.csv
│   ├── fiducial_geometry.csv
│   ├── fiducials_excluded.csv
│   ├── warped_to_gds.png
│   └── warped_to_gds_full.png
│
├── metrology/                      ← edge distance, bias maps, CD/gap, GDS compare
│   ├── warped_edges.png
│   ├── gds_edges_overlay.png
│   ├── edge_distance_stats.csv
│   ├── edge_distance_map.png
│   ├── edge_distance_signed_um.npy
│   ├── local_edge_bias_map.csv / .png
│   ├── printed_from_image.gds
│   ├── compare/
│   │   ├── compare_metrics.csv
│   │   ├── bias_sweep.csv
│   │   └── corner_tip_metrics.csv
│   ├── cd_metrics.csv              ← only with --enable-cd
│   ├── cd_feature_metrics.csv
│   ├── gap_feature_metrics.csv
│   ├── local_cd_bias_map.csv / .png
│   └── local_gap_bias_map.csv / .png
│
├── qc/                             ← primary user-facing report
│   ├── qc_report.html
│   └── qc_overlay.png
│
├── metrics_summary.csv             ← FabricationMetrics aggregate (`metric_name,value`)
├── metrics_per_feature.csv
├── metrics_metadata.json
└── loop_handoff.json               ← stable contract for the next loop stage
```

## Loop / Python API

`optgdsmet` is the compare piece in:

```
topopt / layout  →  fab  →  microscope image  →  optgdsmet  →  performance estimate  →  iterate
```

```python
from pathlib import Path
from optgdsmet.pipeline import AnalysisRequest, run_analysis

result = run_analysis(
    AnalysisRequest(
        image=Path("examples/img_001.tif"),
        gds=Path("examples/design.gds"),
        config=Path("examples/config.yaml"),
        out=Path("out/run1"),
        enable_cd=True,
    )
)
print(result.handoff_path)
print(result.metrics.get("iou"))
```

Downstream tools should read `loop_handoff.json` rather than scraping the CLI log. Performance estimation remains an optional next stage: the GUI can still extract a geometry bitmap and run a user-supplied simulation script.

## Individual Sub-commands

### Rasterize a GDS

```bash
uv run python -m optgdsmet gds-rasterize \
  --gds examples/design.gds \
  --out out/design_mask.png \
  --pixel-size-um 0.05
```

### Detect fiducials only

```bash
uv run python -m optgdsmet detect-fiducials \
  --image examples/img_001.tif \
  --out out/fiducials_annot.png \
  --csv out/fiducials_px.csv
```

### Register image coordinates to GDS coordinates

```bash
uv run python -m optgdsmet register \
  --image examples/img_001.tif \
  --fiducials-px out/fiducials_px.csv \
  --fiducials-gds examples/fiducials_gds.csv \
  --out-dir out/
```

### Generate QC HTML report

```bash
uv run python -m optgdsmet qc-report \
  --image examples/img_001.tif \
  --gds examples/design.gds \
  --transform out/registration/transform_full.json \
  --out out/qc/qc_report.html
```

### Extract printed polygons from warped image

```bash
uv run python -m optgdsmet extract-printed-gds \
  --warped-image out/registration/warped_to_gds.png \
  --out out/metrology/printed_from_image.gds \
  --debug out/metrology/printed_mask.png
```

### Compare design GDS vs. printed GDS

```bash
uv run python -m optgdsmet gds-compare \
  --gds-a examples/design.gds \
  --gds-b out/metrology/printed_from_image.gds \
  --out out/metrology/compare/
```

### Run CD metrology on warped image

```bash
uv run python -m optgdsmet measure-cd \
  --warped-image out/registration/warped_to_gds.png \
  --gds examples/design.gds \
  --layer 1/0 \
  --out out/metrology/cd_metrics.csv \
  --debug out/metrology/cd_debug.png
```

## GUI Prototype (Drag/Drop + Marker Adjustment)

Install GUI dependencies:

```bash
uv sync --extra gui
```

Launch:

```bash
uv run optgdsmet-gui --host 127.0.0.1 --port 8050
```

Then open `http://127.0.0.1:8050` in a browser. The GUI walks through four steps:

1. **Upload** a microscope image and GDS, or load the SEM demo (`img_001.tif`) or optical demo (`img_002.bmp`).
2. **Detect** fiducials, then optionally drag marker centers in the zoom panel.
3. **Run** registration and metrology.
4. **Review** overlay quality, compare metrics, and the loop handoff path.

Performance estimation stays on the Advanced sim tab: extract a geometry bitmap, then run a user-supplied simulation script.

## Robustness Flags

- **Logging:** `--log-level DEBUG|INFO|WARNING|ERROR` on any command.
- **Raster cache:** `gds-rasterize --cache-dir .cache/raster` — masks cached by pixel size + bbox + tag.
- **Corner-fiducial detection mode** (3-mark SEM pattern):
    ```
    detect-fiducials --corner-mode tl_bl_br --expected-count 3 --max-detections 3 --exclude-bottom-frac 0.0
    ```
    Tune `--expected-size-px` (try ~100) and `--min-score` (try ~0.40).
- **ECC refinement:** `run --ecc-refine --ecc-iterations 120` (or set `ecc_refine: 1` in config).
- **Automated image correction:** `run --auto-correct-image` — writes `debug/image_preprocess_metadata.json`.
- **Local fiducial refinement:** `run --local-refine-fiducials` — writes `registration/fiducials_px_refined.csv`.
- **Registration model:** `--registration-model affine|similarity|auto`.
- **Weighted robust refinement:** `--weighted-refine` — uses fiducial quality scores.
- **Edge filtering:** `--edge-strength-quantile 0.70 --edge-min-component-area-px 40 --edge-max-design-distance-um 12.0`.
- **Local bias map resolution:** `--local-map-tile-um 10.0`.
- **CD confidence filtering:** `--measurement-confidence-threshold 0.45`.

## Notebooks

- `notebooks/00_setup_and_quickstart.ipynb` — setup + minimal end-to-end run.
- `notebooks/01_stage_by_stage_pipeline.ipynb` — command-by-command pipeline guide.
- `notebooks/02_interpreting_outputs_and_tuning.ipynb` — output interpretation + robustness tuning.
