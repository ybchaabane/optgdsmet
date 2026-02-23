# optgdsmet

Deterministic scaffold for aligning optical microscope images to GDS layouts and extracting fabrication metrology metrics.

See `SPEC.md` for the full pipeline specification.

## Quickstart

1. Install dependencies:

```bash
uv sync --extra dev
```

2. Show CLI help:

```bash
uv run python -m optgdsmet --help
```

3. Rasterize a GDS into a design mask + metadata:

```bash
uv run python -m optgdsmet gds-rasterize \
  --gds examples/design.gds \
  --out out/design_mask.png \
  --pixel-size-um 0.05
```

4. Run end-to-end pipeline:

```bash
uv run python -m optgdsmet run \
  --image examples/img_001.tif \
  --gds examples/design.gds \
  --fiducials-gds examples/fiducials_gds.csv \
  --config examples/config.yaml \
  --out out/run1
```

This command now also writes `out/run1/gds_ingested.png` and `out/run1/gds_ingested.json` so you can verify exactly what geometry/crop the pipeline ingested from GDS.

5. Detect fiducials and save annotated output + CSV:

```bash
uv run python -m optgdsmet detect-fiducials \
  --image examples/img_001.tif \
  --out out/fiducials_annot.png \
  --csv out/fiducials_px.csv
```

6. Register image coordinates to GDS coordinates:

```bash
uv run python -m optgdsmet register \
  --image examples/img_001.tif \
  --fiducials-px out/fiducials_px.csv \
  --fiducials-gds examples/fiducials_gds.csv \
  --out-dir out/
```

7. Generate QC HTML report with 4 panels:

```bash
uv run python -m optgdsmet qc-report \
  --image examples/img_001.tif \
  --gds examples/design.gds \
  --transform out/transform.json \
  --out out/qc_report.html
```

8. Prototype extraction of printed polygons from warped image:

```bash
uv run python -m optgdsmet extract-printed-gds \
  --warped-image out/warped_to_gds.png \
  --out out/printed_from_image.gds \
  --debug out/printed_mask.png
```

9. Compare design GDS vs printed GDS:

```bash
uv run python -m optgdsmet gds-compare \
  --gds-a examples/design.gds \
  --gds-b out/printed_from_image.gds \
  --out out/compare/
```

10. Run design-guided CD metrology on warped image:

```bash
uv run python -m optgdsmet measure-cd \
  --warped-image out/warped_to_gds.png \
  --gds examples/design.gds \
  --layer 1/0 \
  --out out/cd_metrics.csv \
  --debug out/cd_debug.png
```

## Robustness Flags

- Logging:
  - `--log-level DEBUG|INFO|WARNING|ERROR` on any CLI command.
- Raster cache:
  - `gds-rasterize --cache-dir .cache/raster` caches masks by pixel size + bbox + tag.
- Fiducial outlier reporting:
  - `register --excluded-out out/fiducials_excluded.csv` writes rejected marks from RANSAC.
- Corner-fiducial detection mode (3-mark SEM pattern):
  - `detect-fiducials --corner-mode tl_bl_br --expected-count 3 --max-detections 3 --exclude-bottom-frac 0.08`
  - Tune `--expected-size-px` and `--min-score` (start near `100` and `0.40` for the included SEM example).
- ECC refinement:
  - `register --ecc-refine --gds <design.gds> --ecc-iterations 120`
- Automated image correction:
  - `run --auto-correct-image` and `register --auto-correct-image`
  - Writes `image_preprocess_metadata.json` with correction stats.
- Local fiducial refinement:
  - `run --local-refine-fiducials` and `register --local-refine-fiducials`
  - Writes refined fiducials to `fiducials_px_refined.csv` (run).
- Registration model control:
  - `--registration-model affine|similarity|auto`
  - `auto` selects a model deterministically from correspondence quality.
- Weighted robust refinement:
  - `--weighted-refine`
  - Uses fiducial quality/confidence to refine transform after initial fit.
  - `run` also writes `fiducial_geometry.csv` (cross/box offsets, local contrast).
- Edge-vs-GDS overlay filtering:
  - `--edge-strength-quantile 0.70`
  - `--edge-min-component-area-px 40`
  - Produces `warped_edges.png` and `gds_edges_overlay.png`.
- Local bias map in compare:
  - `gds-compare --local-bias-tile-um 20.0` outputs `local_bias_map.csv` and `local_bias_map.png`.

## Notebooks

- `notebooks/00_setup_and_quickstart.ipynb`: setup + minimal end-to-end run.
- `notebooks/01_stage_by_stage_pipeline.ipynb`: command-by-command pipeline guide.
- `notebooks/02_interpreting_outputs_and_tuning.ipynb`: output interpretation + robustness tuning.
