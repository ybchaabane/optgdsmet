# optgdsmet

Check a fabricated integrated-optics layout against the GDS from a microscope image.

Inverse-designed and topology-optimized structures are dense and freeform. Measuring them by hand is slow, and a missed edge or a guessed scale is easy. optgdsmet is the compare step in that design → fab → image loop: it aligns the microscope image to the layout, extracts the print, and writes overlay, IoU, and CD numbers the next design iteration can use.

optgdsmet started as the compare step of a larger integrated-optics inverse-design project. It is released here as a standalone tool in case the same measurement problem shows up elsewhere.

![Design, fabrication, and characterization loop](docs/flowchart.png)

The tool sits on the return path of that loop: after fabrication and imaging, it turns the microscope image into as-built geometry and metrics that can feed inverse design or a process update. Simulation stays a user-supplied next stage.

![SEM demo overlay: design contours on the aligned microscope image](docs/figures/sem_overlay.png)

On the SEM demo, the design overlay lands on the printed structure. Median overlay residual is 0.137 µm. Device IoU against the design is 0.59, which measures print fidelity rather than alignment. Fiducials stay in the run as control measurements and are left out of these collective scores. Review images carry a scale bar, a color key, and the main metrics under the field of view.

## What it does

1. Detect cross-in-box fiducials when they are present, or register from structure contours when they are missing or weak.
2. Warp the microscope image into GDS coordinates.
3. Measure overlay residual, edge placement, printed-mask XOR/IoU, optional CD/gap bias, and fab rules such as min thickness, min gap, and min radius.
4. Write `loop_handoff.json` for a downstream performance estimate or design update.

The pipeline is deterministic.

```
layout / GDS  →  fabrication  →  microscope image  →  optgdsmet  →  metrics + printed GDS  →  iterate
```

## Metrics

These are the names that appear in `metrics_summary.csv`, `loop_handoff.json`, and the review-image footer.

| Name | What it measures | How to read it |
| --- | --- | --- |
| Overlay residual | Median distance from detected image edges to the design boundary after alignment, excluding fiducial boxes | Alignment quality. On the SEM demo it is about 0.137 µm. |
| Overlay p95 | 95th-percentile overlay residual | Higher than the median on SEM images because edge bloom sits outside the GDS contour. |
| RMS | Root-mean-square fiducial residual | A 3-point affine can drive this near zero even when the overlay is imperfect. Do not use it alone. |
| IoU | Intersection over union of the printed geometry and the design, excluding fiducial boxes | Print fidelity, not alignment. A well-aligned but process-shifted print can land near 0.5. SEM demo device IoU: 0.59. |
| Fiducial controls | The same overlay, IoU, thickness, and CD checks run on the cropped marks | Use these to see whether the marks printed, without letting them move the device medians. |
| Dice | Overlap score related to IoU, `2 ∩ / (A + B)` | Same role as IoU; slightly less harsh on partial overlap. |
| XOR area | Area that belongs to the print or the design, but not both | Grows when the printed shape differs from the layout. |
| Edge bias | Signed distance from printed edges to the design boundary | Positive mean: features under-sized. Negative mean: features over-sized. |
| Best-fit bias | Single global bias that best matches print to design | Compact process-bias number. Sign matches edge bias. |
| CD | Critical dimension: measured feature width | Compared with the design width at sampled sites. |
| CD bias | Measured width minus design width | Positive: printed wider than designed. SEM demo device median: about −0.45 µm. |
| Gap | Spacing between neighbouring features | Same idea as CD, for the void rather than the solid. Gaps that touch a fiducial box stay in the control file. |
| Gap bias | Measured gap minus design gap | Positive: printed gap wider than designed. |
| Corner retreat | How far a design corner sits from the printed boundary | Proxy for corner rounding. |
| Island / hole fidelity | Whether small design islands and holes appear in the print, and how well they overlap | Catches missing or filled small features that IoU can hide. |
| Min thickness | Smallest inscribed-disk diameter on the solid, measured on the design and on the print | Fab linewidth floor. Compare `design_min_thickness_um` with `print_min_thickness_um`. |
| Min gap | Smallest inscribed-disk diameter on the void between features | Fab spacing floor. The exterior field around the layout is excluded. |
| Min radius | 5th percentile of local radii of curvature after 0.10 µm contour smoothing | Fab bend-radius floor. The absolute minimum is also written; on a raster it is dominated by sharp corners and pixel staircasing. |
| Min area / min hole area | Smallest solid island and smallest enclosed hole | Catches tiny leftover features and pinholes. |

Use overlay residual to judge alignment. Use IoU, edge bias, CD, gap, and the fab-rule mins to judge the print against the design. Headline IoU in `metrics_summary.csv` and `loop_handoff.json` is the device score. `compare_metrics.csv` keeps the full-layout IoU, including fiducials. Flag details and file names are in [SPEC.md](SPEC.md).

## Limitations

The working grid follows the config pixel size, 25 nm/px on the lab demos. SEM edge bloom and contour noise keep overlay p95 above the median. Printed GDS outlines currently drop holes, so hole-area and print fab-rule checks use `printed_mask.png`. CD and gap sampling look for straight rectangular sites, so freeform inverse-design curves are covered more completely by overlay, IoU, edge bias, and the fab-rule maps than by the CD table.

## Quickstart

Requires Python 3.11 or later.

```bash
uv sync --extra dev
uv run optgdsmet run \
  --image examples/img_001.tif \
  --gds examples/design.gds \
  --config examples/config.yaml \
  --out out/sem_demo \
  --enable-cd
```

Optical demo:

```bash
uv run optgdsmet run \
  --image examples/img_002.bmp \
  --gds examples/design.gds \
  --config examples/config.yaml \
  --out out/optical_demo \
  --enable-cd
```

GUI:

```bash
uv sync --extra gui
uv run optgdsmet-gui --host 127.0.0.1 --port 8050
```

Open `http://127.0.0.1:8050`, then load the SEM or optical demo.

A successful run writes `out/sem_demo/qc/qc_overlay.png`, metrics CSVs, a printed GDS, and `loop_handoff.json`. The warped working image stays unannotated so later metrology still sees the raw pixels.

## Python API

```python
from pathlib import Path
from optgdsmet.pipeline import AnalysisRequest, run_analysis

result = run_analysis(
    AnalysisRequest(
        image=Path("examples/img_001.tif"),
        gds=Path("examples/design.gds"),
        config=Path("examples/config.yaml"),
        out=Path("out/sem_demo"),
        enable_cd=True,
    )
)
print(result.handoff_path)
print(result.metrics.get("iou"))
```

Downstream tools should read `loop_handoff.json`.

## Demo assets

| File | Role |
| --- | --- |
| `examples/img_001.tif` | Cropped SEM image with three cross-in-box fiducials |
| `examples/img_002.bmp` | Optical image of the same structure |
| `examples/design.gds` | Corresponding layout |
| `examples/config.yaml` | Detection and raster settings |

The instrument banner and microscope metadata were cropped from the SEM image. See [examples/README.md](examples/README.md).

## Documentation

- [notebooks/00_setup_and_quickstart.ipynb](notebooks/00_setup_and_quickstart.ipynb) — install and run the SEM demo
- [notebooks/01_stage_by_stage_pipeline.ipynb](notebooks/01_stage_by_stage_pipeline.ipynb) — detection, registration, compare, CD
- [notebooks/02_interpreting_outputs_and_tuning.ipynb](notebooks/02_interpreting_outputs_and_tuning.ipynb) — how to read overlay, IoU, and CD outputs
- [SPEC.md](SPEC.md) — flags, metrics, and file contracts
- [docs/optgdsmet-overview.pdf](docs/optgdsmet-overview.pdf) — short overview deck

Optional extra: `uv sync --extra dev --extra synth` then `uv run optgdsmet generate-synthetic --out out/synthetic` for a paired synthetic GDS plus SEM and phase-contrast images. Add `--no-fiducials` to exercise contour registration.

## Citation

If you use optgdsmet, please cite it via [CITATION.cff](CITATION.cff). License: Apache-2.0.
