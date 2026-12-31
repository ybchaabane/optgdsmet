# optgdsmet — Pipeline Specification

## 1. Goal

`optgdsmet` is a deterministic Python pipeline for the compare step of an integrated-optics design → fab → image loop. Inverse-designed and topology-optimized layouts are awkward to measure by hand, so the pipeline:

- aligns optical or SEM microscope images to a GDS layout, using cross-in-box fiducials when they are present and contour matching when they are missing or weak,
- warps the image into GDS coordinate space,
- computes fabrication fidelity metrology (edge distances, CD/gap bias, XOR area, corner rounding, min thickness/gap/radius),
- emits structured per-feature and summary CSV reports, QC overlays, an HTML report, and `loop_handoff.json`.

No machine learning is used. Everything is deterministic given the same inputs and config.

---

## 2. Inputs

### Required

| Flag       | Description                                               |
| ---------- | --------------------------------------------------------- |
| `--image`  | Microscope image (`.png`, `.tif`, 8-bit grayscale or BGR) |
| `--gds`    | Source GDS layout file                                    |
| `--config` | YAML config file (see §7)                                 |
| `--out`    | Output directory (created if absent)                      |

### Optional

| Flag                                            | Description                                                       |
| ----------------------------------------------- | ----------------------------------------------------------------- |
| `--fiducials-gds <csv>`                         | Nominal fiducial centres in GDS µm. Omit to auto-detect from GDS. |
| `--fiducials-px <csv>`                          | Pre-detected pixel-space fiducials (skip detection stage)         |
| `--registration-model affine\|similarity\|auto` | Transform model; `auto` picks from correspondence quality         |
| `--weighted-refine`                             | Re-weight transform fit by fiducial quality                       |
| `--local-refine-fiducials`                      | Sub-pixel refine detected centres before matching                 |
| `--auto-correct-image`                          | Apply flat-field / contrast correction before detection           |
| `--enable-cd`                                   | Run design-guided CD / gap metrology (Step 6)                     |
| `--skip-printed-gds`                            | Skip Steps 4–5 (printed extraction + GDS compare)                 |
| `--cd-layer <layer/datatype>`                   | GDS layer for CD measurement, default `1/0`                       |
| `--edge-strength-quantile`                      | Canny-like quantile threshold for edge detection                  |
| `--edge-min-component-area-px`                  | Remove edge components smaller than this (px²)                    |
| `--edge-distance-map-clip-um`                   | Clip colour scale on edge-distance heatmap                        |
| `--local-map-tile-um`                           | Tile size for local bias maps in µm                               |
| `--measurement-confidence-threshold`            | Confidence cutoff for CD/gap inclusion (0–1)                      |

---

## 3. Pipeline Overview (6 Steps)

```
Image + GDS + config
      │
      ▼
[Step 1]  Preprocess image → detect fiducials (cross-in-box template matching)
      │
      ▼
[Step 2]  If at least three fiducials match: affine/similarity fit, then contour refine if overlay improves
          If fewer than three fiducials: contour / directionality registration
          → warp image into GDS coordinate frame
          → measure overlay edge residual and fiducial-triangle consistency
          → optionally refine with ECC if overlay residual is high
      │
      ▼
[Step 3]  Generate QC HTML report (4 panels)
      │
      ▼
[Step 4]  Design-prior guided segmentation of the warped image → extract printed polygons → write GDS
      │
      ▼
[Step 5]  Compare design GDS vs. printed GDS (XOR, bias sweep, corner/tip metrics)
      │
      ▼
[Step 6]  CD / gap metrology guided by GDS feature geometry
      │
      ▼
Measure fab rules on design and print: min thickness, gap, radius, area
      │
      ▼
Aggregate FabricationMetrics → metrics_summary.csv + metrics_per_feature.csv
      │
      ▼
Write loop_handoff.json for the next design/fab/image/compare stage
```

---

## 4. Step-by-Step Detail

### Step 1 — Image preprocessing and fiducial detection

**Module:** `optgdsmet.vision`

1. Load the microscope image (8-bit, grayscale normalised).
2. Optionally apply `auto_correct_microscope_image`: flat-field correction, histogram stretch, mild denoising. Results saved to `debug/image_preprocess_metadata.json`.
3. Rasterise the GDS to a binary mask at `pixel_size_nm_per_px` resolution (cached in `debug/.cache_raster/`). This determines the alignment reference grid.
4. Run cross-in-box fiducial template matching on the image using `FiducialSpec` from config. Produces `detection_score` per fiducial.
5. If `--fiducials-gds` is omitted, auto-detect nominal GDS fiducials from the GDS raster using the same template. Writes `debug/fiducials_gds_auto.csv` and `debug/gds_fiducials_auto.png`.

**Outputs (Step 1):**

- `debug/image_preprocessed.png` — grayscale image after correction
- `debug/image_overlay_preprocessed.png` — BGR copy used for overlay warping
- `debug/fiducials_annot.png` — detected fiducial centres annotated on image, with a review footer after registration
- `debug/gds_ingested.png` — GDS rasterised at config pixel size
- `debug/gds_ingested.json` — bbox and pixel-size metadata for the ingestion
- `debug/gds_ingested_with_fiducials.png` — GDS raster with nominal fiducial positions overlaid

### Step 2 — Registration and warping

**Module:** `optgdsmet.registration`

1. Match image-space fiducials (pixels) to GDS-space fiducials (µm) using Hungarian assignment gated at 75% of max distance.
2. Estimate affine (or similarity) transform `M` (3×3) via RANSAC. `M` maps image pixels → GDS µm.
3. If at least three fiducials are available, use that pose as a coarse helper, then try contour refinement and keep it when overlay residual improves.
4. If fewer than three fiducials are available, register from directionality maps and contour matching.
5. Optionally apply ECC (Enhanced Correlation Coefficient) refinement. Auto ECC runs when median overlay residual is above 0.20 µm and is kept only if the residual does not worsen.
6. Optionally apply weighted robust re-fit using per-fiducial quality scores.
7. Warp the preprocessed image onto the GDS raster grid using `cv2.warpAffine` with `WARP_INVERSE_MAP` so every pixel in the output canvas is pulled from the correct source location.
8. Compute signed edge distances between the warped Canny-like edges and the GDS design boundary.
9. Write per-tile local edge-bias map.

**Outputs (Step 2):**

- `registration/transform.json` — 3×3 affine, RMS residual, inlier count, pixel size, bbox
- `registration/transform_full.json` — same for the expanded full-footprint bbox
- `registration/residuals.csv` — per-fiducial residuals (µm) and inlier flag
- `registration/residuals_quiver.png` — vector plot of per-fiducial alignment errors
- `registration/fiducials_px.csv` — detected pixel-space fiducial coordinates
- `registration/fiducial_geometry.csv` — cross/box offsets and local contrast for each fiducial
- `registration/fiducials_excluded.csv` — RANSAC outlier fiducials
- `registration/fiducials_px_refined.csv` — sub-pixel refined centres (if `--local-refine-fiducials`)
- `registration/warped_to_gds.png` — image warped into the design bbox; left unannotated for downstream metrology
- `registration/warped_to_gds_full.png` — image warped into the full image footprint bbox; also unannotated
- `registration/warped_fiducials_debug.png` — warped image with fiducials annotated
- `registration/warped_fiducials_debug_full.png` — full-bbox version
- `registration/image_fiducials_debug.png` — original image with matched fiducials and GDS-projected positions
- `metrology/warped_edges.png` — Canny-like edge mask on warped image
- `metrology/gds_edges_overlay.png` — GDS edges + warped edges overlaid, with a review footer
- `metrology/edge_distance_stats.csv` — summary statistics of signed edge-to-GDS-boundary distances
- `metrology/edge_distance_map.png` — per-pixel signed distance heatmap (colour coded)
- `metrology/edge_distance_signed_um.npy` — full float32 signed distance raster
- `metrology/local_edge_bias_map.csv` — per-tile median signed edge bias
- `metrology/local_edge_bias_map.png` — heatmap of the per-tile values

### Step 3 — QC HTML report (initial)

**Module:** `optgdsmet.reports`

Generates a self-contained HTML report with embedded images:

- Original preprocessed image
- GDS-overlay (design contour on warped image, 4-panel)
- Fiducial residuals quiver plot
- Edge-overlay panel

Refreshed after Step 6 if CD metrology is run (adds confidence summary panel).

**Outputs (Step 3):**

- `qc/qc_report.html` — standalone HTML QC summary
- `qc/qc_report_assets/` — panel PNGs embedded in the report

### Step 4 — Printed GDS extraction

**Module:** `optgdsmet.metrology.printed`

1. Threshold the warped image to produce a binary printed mask.
2. Morphological clean-up.
3. Vectorise mask regions → GDS polygons → write as a GDS file (layer 101).

**Outputs (Step 4):**

- `metrology/printed_from_image.gds` — extracted manufactured geometry
- `metrology/printed_mask.png` — binary mask used for extraction

### Step 5 — GDS comparison

**Module:** `optgdsmet.metrology.gds_compare`

1. Load design polygons and printed polygons as Shapely geometry.
2. Pre-simplify with `tolerance=0.002 µm` to keep buffer operations fast.
3. Compute raw XOR, intersection, union → IoU, Dice coefficients.
4. Sweep a morphological bias (±0.5 µm in ≤21 steps): for each bias value, dilate/erode the printed geometry and recompute XOR area. The bias that minimises XOR is the **global best-fit bias**.
5. Corner/tip retreat analysis: for every near-right-angle corner (45°–135°) in the design boundary, measure the distance from the design corner to the printed boundary.
6. Line-end shortening analysis for rectangle-like features.
7. Defect detection: flag significant disconnected XOR regions.

**Outputs (Step 5, inside `metrology/compare/`):**

- `compare_metrics.csv` — full-layout IoU, Dice, XOR area, best-fit bias. Headline device IoU lives in `metrics_summary.csv` after fiducial boxes are cropped.
- `bias_sweep.csv` — XOR area at each bias step
- `xor_vs_bias.png` — XOR-area vs. bias curve plot
- `corner_tip_metrics.csv` — per-corner retreat values
- `corner_tip_debug.png` — annotated corner retreat plot
- `defect_report.csv` — significant XOR-region detections
- `defect_debug.png` — defect bounding boxes overlaid on XOR
- `xor_result.gds` — XOR polygon written as GDS (layer 200)
- `metrics.csv` — legacy flat summary (subset of compare_metrics.csv)

### Step 6 — CD / gap metrology (optional, `--enable-cd`)

**Module:** `optgdsmet.metrology.edge_cd`

1. For each design polygon on the target layer, classify it as a rectangular feature.
2. Extract the skeleton orientation from the design polygon.
3. Sample cross-sections perpendicular to the feature skeleton in the warped image.
4. Fit the intensity profile to locate the two edges → measured width.
5. For every adjacent feature pair (gaps), measure the gap as the distance between nearest edges in the warped image.
6. Assign a `confidence_score` per measurement based on profile quality. Apply `measurement_confidence_threshold` to filter low-quality results.
7. Write per-tile local bias maps for CD and gap.

**Outputs (Step 6):**

- `metrology/cd_metrics.csv` — global CD summary (mean, median, std, bias, feature count)
- `metrology/cd_debug.png` — cross-section sample positions overlaid on warped image
- `metrology/cd_feature_metrics.csv` — per-feature CD measurements for the device. Fiducial sites move to `fiducial_cd_metrics.csv` when marks are found.
- `metrology/gap_feature_metrics.csv` — per-gap measurements for the device. Gaps that touch a fiducial box move to `fiducial_gap_metrics.csv`.
- `metrology/excluded_measurements.csv` — features/gaps below confidence threshold
- `metrology/measurement_confidence_summary.csv` — threshold, kept/excluded counts
- `metrology/local_cd_bias_map.csv` / `.png` — per-tile median CD bias
- `metrology/local_gap_bias_map.csv` / `.png` — per-tile median gap bias

### Aggregation — FabricationMetrics

After all steps, a `FabricationMetrics` dataclass is populated from all available results and written as top-level summaries:

- `metrics_summary.csv` — global aggregate as `metric_name,value` rows
- `metrics_per_feature.csv` — per-feature breakdown
- `metrics_metadata.json` — paths and scopes for all metric CSVs
- `loop_handoff.json` — stable contract for the next loop stage

---

## 5. Output Directory Structure

```
<out>/
├── debug/                          ← intermediate/diagnostic
│   ├── .cache_raster/              ← GDS raster cache (keyed by file+bbox+pixel_size)
│   ├── gds_ingested.png
│   ├── gds_ingested.json
│   ├── gds_ingested_with_fiducials.png
│   ├── gds_fiducials_auto.csv      ← auto-detected GDS fiducials (if no --fiducials-gds)
│   ├── gds_fiducials_auto.png
│   ├── fiducials_annot.png
│   ├── image_preprocessed.png
│   ├── image_overlay_preprocessed.png
│   └── image_preprocess_metadata.json  ← only written if --auto-correct-image
│
├── registration/
│   ├── transform.json
│   ├── transform_full.json
│   ├── residuals.csv
│   ├── residuals_quiver.png
│   ├── fiducials_px.csv
│   ├── fiducial_geometry.csv
│   ├── fiducials_excluded.csv
│   ├── fiducials_px_refined.csv    ← only with --local-refine-fiducials
│   ├── warped_to_gds.png
│   ├── warped_to_gds_full.png
│   ├── warped_fiducials_debug.png
│   ├── warped_fiducials_debug_full.png
│   └── image_fiducials_debug.png
│
├── metrology/
│   ├── warped_edges.png
│   ├── gds_edges_overlay.png
│   ├── edge_distance_stats.csv
│   ├── edge_distance_map.png
│   ├── edge_distance_signed_um.npy
│   ├── local_edge_bias_map.csv / .png
│   ├── printed_from_image.gds      ← only without --skip-printed-gds
│   ├── printed_mask.png
│   ├── compare/                    ← only without --skip-printed-gds
│   │   ├── compare_metrics.csv
│   │   ├── bias_sweep.csv
│   │   ├── xor_vs_bias.png
│   │   ├── corner_tip_metrics.csv
│   │   ├── corner_tip_debug.png
│   │   ├── defect_report.csv
│   │   ├── defect_debug.png
│   │   └── xor_result.gds
│   ├── cd_metrics.csv              ← only with --enable-cd
│   ├── cd_debug.png
│   ├── cd_feature_metrics.csv
│   ├── gap_feature_metrics.csv
│   ├── fiducial_cd_metrics.csv
│   ├── fiducial_gap_metrics.csv
│   ├── excluded_measurements.csv
│   ├── measurement_confidence_summary.csv
│   ├── local_cd_bias_map.csv / .png
│   ├── local_gap_bias_map.csv / .png
│   └── fab_rules/
│       ├── fab_rules_summary.csv
│       ├── fab_rules_samples.csv
│       ├── design_thickness_map.png
│       ├── print_thickness_map.png
│       ├── design_gap_map.png
│       ├── print_gap_map.png
│       ├── thickness_hist.png
│       ├── gap_hist.png
│       └── radius_hist.png
│
├── qc/
│   ├── qc_report.html
│   ├── qc_report_assets/
│   └── qc_overlay.png
│
├── metrics_summary.csv
├── metrics_per_feature.csv
├── metrics_metadata.json
└── loop_handoff.json
```

---

## 6. Metrics Reference

### 6.1 Edge-distance metrics (`metrology/edge_distance_stats.csv`)

Computed by comparing the Canny-like edge map on the warped image against the GDS design boundary raster.

**Sign convention:** positive = edge lies _outside_ the design mask (feature under-sized / eroded); negative = edge lies _inside_ (feature over-sized / expanded).

| Field                          | Units | Definition                                     |
| ------------------------------ | ----- | ---------------------------------------------- |
| `signed_mean_um`               | µm    | Mean over all edge pixels                      |
| `signed_median_um`             | µm    | Median signed distance                         |
| `mean_abs_um`                  | µm    | Mean absolute distance (overall edge accuracy) |
| `median_abs_um`                | µm    | Median absolute distance                       |
| `p95_abs_um`                   | µm    | 95th-percentile absolute distance              |
| `max_abs_um`                   | µm    | Maximum absolute distance                      |
| `count`                        | —     | Total edge pixels measured                     |
| `inside_count`/`outside_count` | —     | Edge pixels inside / outside design boundary   |

### 6.2 XOR / overlap metrics (`metrology/compare/compare_metrics.csv`)

| Field                   | Definition                                                                                    |
| ----------------------- | --------------------------------------------------------------------------------------------- |
| `xor_area_um2`          | Symmetric difference area. Zero = perfect overlap.                                            |
| `xor_area_fraction`     | XOR / design area — dimensionless, process-size-independent                                   |
| `iou`                   | Intersection-over-Union ∈ [0, 1]. > 0.85 is typically good.                                   |
| `dice`                  | 2·intersection / (design_area + printed_area) ∈ [0, 1]                                        |
| `best_fit_bias_um`      | Bias minimising XOR area (the global process bias). Positive = erosion; negative = expansion. |
| `best_fit_xor_area_um2` | XOR area at the best-fit bias                                                                 |

**Bias sweep** (`bias_sweep.csv`): the printed geometry is progressively dilated/eroded and XOR area recorded. The minimum of this curve is `best_fit_bias_um`.

### 6.3 CD metrics (`metrology/cd_feature_metrics.csv`)

| Field                    | Units | Definition                                                   |
| ------------------------ | ----- | ------------------------------------------------------------ |
| `design_width_um`        | µm    | Nominal width from GDS                                       |
| `measured_width_mean_um` | µm    | Mean measured width across all cross-sections                |
| `measured_width_std_um`  | µm    | Std dev along the feature (line-width roughness proxy)       |
| `width_bias_um`          | µm    | `measured − design`. Positive = feature wider than designed. |
| `num_samples`            | —     | Number of valid cross-sections                               |
| `confidence_score`       | —     | Profile quality ∈ [0, 1]                                     |
| `feature_class`          | —     | Orientation class (horizontal, vertical, diagonal)           |

### 6.4 Gap metrics (`metrology/gap_feature_metrics.csv`)

| Field             | Units | Definition                                                                          |
| ----------------- | ----- | ----------------------------------------------------------------------------------- |
| `design_gap_um`   | µm    | Nominal gap from GDS                                                                |
| `measured_gap_um` | µm    | Measured gap in warped image                                                        |
| `gap_bias_um`     | µm    | `measured − design`. Positive = gap wider than designed (erosion between features). |

### 6.5 Corner / tip retreat (`metrology/compare/corner_tip_metrics.csv`)

For every near-right-angle corner (45°–135°) in the design boundary, the distance from the corner to the nearest printed boundary is recorded.

| Field                        | Definition                                                                                       |
| ---------------------------- | ------------------------------------------------------------------------------------------------ |
| `corner_x_um`, `corner_y_um` | GDS coordinates of the nominal corner                                                            |
| `retreat_um`                 | Positive = corner eroded inward (rounding); negative = printed boundary overshoots design corner |

`corner_rounding_proxy_mean_um` in `metrics_summary.csv` is the mean of all `retreat_um` values.

### 6.6 Local bias maps

All local maps tile the bbox into `local_map_tile_um × local_map_tile_um` cells and record the **median** of the metric within each tile.

| Map                   | Source metric                       | Meaning                                      |
| --------------------- | ----------------------------------- | -------------------------------------------- |
| `local_edge_bias_map` | `signed_distance_um` per edge pixel | Spatial variation in edge-placement error    |
| `local_cd_bias_map`   | `width_bias_um` per feature         | Where features are over/under-printed        |
| `local_gap_bias_map`  | `gap_bias_um` per gap               | Where gaps are systematically wider/narrower |

Uniform colour = spatially homogeneous process. Gradients or hotspots indicate mask tilt, illumination variation, or stitching artefacts.

### 6.7 FabricationMetrics aggregate (`metrics_summary.csv`)

One-row summary populated from whichever steps ran:

| Field                                        | Source                        |
| -------------------------------------------- | ----------------------------- |
| `edge_distance_signed_mean_um`               | Step 2 edge-distance          |
| `edge_distance_p95_abs_um`                   | Step 2                        |
| `cd_bias_mean_um`, `cd_bias_std_um`          | Step 6 CD                     |
| `cd_bias_nm`                                 | Step 6 (nm, backwards-compat) |
| `gap_bias_mean_um`                           | Step 6 gap                    |
| `global_best_fit_bias_um`                    | Step 5 XOR sweep              |
| `xor_area_um2`, `iou`, `dice`                | Step 5, then device crop when fiducials are found. `iou_with_fiducials` keeps the full-layout compare score. |
| `corner_rounding_proxy_mean_um`              | Step 5 corner/tip             |
| `island_present_count`, `hole_present_count` | Step 5 printed mask           |
| `design_min_thickness_um`, `print_min_thickness_um` | Fab-rule thickness     |
| `design_min_gap_um`, `print_min_gap_um`      | Fab-rule gap                  |
| `design_min_radius_um`, `print_min_radius_um` | Fab-rule radius              |
| `design_min_area_um2`, `print_min_area_um2`  | Fab-rule area                 |

### 6.8 Fab rules (`metrology/fab_rules/`)

These measurements run on the design raster and, when a printed mask exists, on the print. They use the working pixel grid.

- **Thickness**: twice the distance-transform value at solid peaks. This is the diameter of the largest disk that fits in the feature at that site.
- **Gap**: the same disk diameter on the void. Peaks within 2 px of the image border, and gaps wider than 5 µm, are ignored so the empty field around the layout does not become a gap.
- **Radius**: local radius of curvature on contours smoothed by 0.10 µm. `min_radius_um` is the 5th percentile of tight-bend radii. `min_radius_abs_um` is the raw minimum.
- **Area**: smallest solid component and smallest enclosed hole, ignoring components smaller than 4 px.

When corner fiducials are found, their padded boxes are cropped out of collective device measurements: overlay residual, edge bias, IoU/Dice/XOR, CD median, gap median, and the fab-rule mins. The marks are still measured and written to `metrology/fab_rules/fiducial_controls.csv`, `metrology/fiducial_cd_metrics.csv`, and `metrology/fiducial_gap_metrics.csv`. A gap is a control measurement when either endpoint, or the gap midpoint, falls inside a fiducial box. Print fab-rule measurements use the extracted printed mask, which keeps holes that the printed GDS outline drops. Components smaller than 4 px are dropped before the thickness and radius checks.

Headline IoU, Dice, and XOR in `metrics_summary.csv` and `loop_handoff.json` are the device scores. `metrology/compare/compare_metrics.csv` still reports the full layout, including fiducials. `iou_with_fiducials` stores that full-layout IoU next to the device score.

---

## 7. Configuration File Reference

```yaml
pixel_size_nm_per_px: 76.949 # Public synthetic demo. Experimental lab runs used 25.0. Must match microscope calibration.

fiducial_spec:
    expected_size_px: 100.0 # Cross arm length template size in pixels
    search_radius_px: 40.0 # Template matching search band (pixels)
    min_contrast: 0.15 # Minimum local contrast for a valid detection
    min_score: 0.30 # Minimum normalised template match score
    max_detections: 3 # Total detections allowed before trimming
    expected_count: 3 # Must match the number of fiducials in fiducials_gds.csv
    corner_mode: tl_bl_br # Which corners are used (top-left, bottom-left, bottom-right)
    exclude_bottom_frac: 0.08 # Ignore detections in bottom N fraction of the image

thresholds:
    binarization: 0.5 # Intensity threshold for printed mask extraction (0–1)
    xor_bias_step_nm: 50.0 # Bias sweep step size in nm (minimum enforced: 20 nm)
    corner_window_px: 7.0 # Window radius for corner-fiducial geometry extraction
    ecc_refine: 0 # Set to 1 to enable ECC image-level refinement
    local_map_tile_um: 10.0 # Tile size for local bias maps (µm)
    measurement_confidence_threshold: 0.45 # CD/gap confidence cutoff
```

---

## 8. Package Layout

```
src/optgdsmet/
├── cli/          main.py — argument parsing + 6-step orchestration
├── pipeline.py   — AnalysisRequest, run_analysis, loop_handoff.json
├── config.py     — load_config(), FiducialSpec, pipeline config dataclasses
├── synth.py      — phenomenological SEM and phase-contrast generator
├── validation/   synthetic sweep, independent registration checks, and reports
├── gds/          layout.py, rasterize.py, fiducials.py
├── geometry/     frame.py — GdsFrame pixel↔µm coordinate helpers
├── gui/          dash_app.py — stepwise compare GUI
├── io/           files.py, metadata.py
├── metrology/    edge_cd.py, edge_distance.py, fab_rules.py, gds_compare.py,
│                 local_maps.py, metrics.py, printed.py
├── registration/ alignment.py, contour.py, quality.py
├── reports/      annotate.py, outputs.py, qc.py
└── vision/       fiducials.py, microscope.py, synthetic.py
```

---

## 9. How to Interpret Outputs

**Registration quality** (`registration/transform.json`, `loop_handoff.json`):

- `overlay_median_edge_residual_um` — median distance from detected image edges to the design boundary after warp. This is the primary alignment metric. Units: µm. On the experimental SEM run it is 0.137 µm. On the public synthetic SEM demo it is 0.000 µm. That synthetic median is not an independent registration check after contour refinement.
- `overlay_p95_edge_residual_um` — 95th-percentile overlay residual. SEM edge bloom can keep this higher than the median.
- `triangle_scale_ratio` / `triangle_angle_error_deg` — consistency of the three-fiducial triangle after the fit.
- `rms_um` — RMS of fiducial residuals. A 3-point affine can drive this near zero even when the overlay is imperfect, so do not use it alone.
- Overlay residual is not an independent registration check when contour refinement used the same design contours. Synthetic pose error, unused landmarks, and held-out contours are documented in [docs/validation](docs/validation/README.md).
- `inlier_count` / `num_points` — all or nearly all fiducials should be inliers when marks are used.

**Review images** (`qc/qc_overlay.png`, `metrology/gds_edges_overlay.png`, `debug/fiducials_annot.png`):

- A footer under the field of view shows a scale bar derived from the registration pixel size, a color key, and the main metrics when they are available.
- The warped working images stay unannotated.

**Alignment visualisation** (`registration/residuals_quiver.png`, `qc/qc_report.html`):

- Arrows should be short and randomly oriented. Systematic arrows in one direction indicate a residual translation or rotation error.

**Edge bias** (`metrology/edge_distance_stats.csv`):

- `signed_mean_um` near 0 = edges match design intent on average.
- Positive mean = features under-sized (erosion / under-exposure).
- Negative mean = features over-sized (expansion / over-exposure).

**XOR / global bias** (`metrology/compare/compare_metrics.csv`):

- IoU and Dice compare printed geometry with the design. They measure process fidelity, not alignment. A well-aligned but process-shifted print can land near IoU 0.5. Experimental SEM device IoU is 0.585. The public synthetic SEM demo device IoU is 0.388, because printed-mask extraction fills narrow freeform gaps.
- Read device IoU from `metrics_summary.csv`. The compare CSV is the full-layout score and will sit lower when fiducial boxes are included.
- `best_fit_bias_um` is the single most robust number for process bias; its sign convention matches `edge_distance_signed_mean_um`.

**CD bias** (`metrology/cd_metrics.csv`):

- `width_bias_um` = measured width minus design width. Units: µm.
- Positive `width_bias_um` = features printed wider than designed.
- Negative `width_bias_um` = features printed narrower than designed.
- Experimental SEM device median CD bias is −0.449 µm.
- Large `measured_width_std_um` relative to `design_width_um` indicates line-width roughness or CD non-uniformity.
- CD sampling looks for straight sites. Freeform curves are better judged with overlay residual, IoU, edge bias, and the fab-rule maps.

**Corner rounding** (`metrology/compare/corner_tip_metrics.csv`):

- `retreat_um > 0.1 µm` suggests measurable corner rounding at 0.025 µm/px resolution.

**Local bias maps**:

- Uniform colour = spatially homogeneous process.
- Gradients or hotspots identify regions with elevated process variation (lens field, mask tilt, stitching).

## 10. Limitations

- Raster metrics use the config pixel size. The experimental lab runs use 25 nm/px. The public synthetic demo uses about 77 nm/px.
- SEM edge bloom keeps overlay p95 above the median even when the median overlay is good.
- Printed GDS extraction writes outer outlines, so holes are measured on `printed_mask.png`.
- CD and gap sampling is built around straight rectangular sites. Freeform inverse-design curves are better judged with overlay residual, IoU, edge bias, and the fab-rule maps.

## 11. Evidence classes

- **Experimentally demonstrated:** laboratory SEM and optical images of a fabricated freeform structure, aligned and compared with the corresponding GDS. Derived overlays and report subsets are public; the raw images and layout are not redistributed.
- **Synthetically validated:** the public freeform demo, with rendered SEM and phase-contrast images and a matching original GDS.
- **Theoretically supported:** the file contract for `loop_handoff.json` as a compare-step output. Downstream simulation remains user-supplied.
- **Unsupported:** treating the CD table as a complete freeform linewidth map, or treating a 3-point fiducial RMS as a substitute for overlay residual.

## 12. Modalities, geometry, and fiducials

- Inputs: 8-bit SEM or optical / phase-contrast microscope images, plus a GDS layout.
- Geometry: dense freeform integrated-optics layouts are the intended case. Rectilinear test structures also run.
- Fiducials: optional cross-in-box marks. The public demo uses three marks at top-left, bottom-left, and bottom-right. If fewer than three marks are found, contour registration is used.
- Assumptions: image and GDS show the same structure; config pixel size is close enough for the working raster; printed features have enough local contrast for edge detection.
