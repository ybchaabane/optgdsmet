# optgdsmet

Check a fabricated integrated-optics layout against the GDS from a microscope image.

Inverse-designed and topology-optimized structures are dense and freeform. Measuring them by hand is slow, and a missed edge or a guessed scale is easy. optgdsmet is the compare step in that design → fab → image loop: it aligns the microscope image to the layout, extracts the print, and writes overlay, IoU, and CD numbers the next design iteration can use.

optgdsmet started as the compare step of a larger integrated-optics inverse-design project. It is released here as a standalone tool in case the same measurement problem shows up elsewhere.

![Design, fabrication, and characterization loop](docs/flowchart.png)

The tool sits on the return path of that loop: after fabrication and imaging, it turns the microscope image into as-built geometry and metrics that can feed inverse design or a process update. Simulation stays a user-supplied next stage.

## Representative results

![Experimental and synthetic overlays](docs/figures/hero_comparison.png)

The top row is experimental: laboratory SEM and optical images of a fabricated freeform structure, with design contours drawn after alignment. The bottom row is the public synthetic demo, generated to resemble that case without redistributing the raw lab files.

| Case | Evidence | Overlay residual | Device IoU | Device CD bias median |
| --- | --- | --- | --- | --- |
| Experimental SEM | Experimentally demonstrated | 0.137 µm | 0.585 | −0.449 µm |
| Experimental optical | Experimentally demonstrated | 0.103 µm | 0.610 | −0.567 µm |
| Synthetic SEM | Synthetically validated | 0.000 µm | 0.388 | −1.366 µm |
| Synthetic phase-contrast | Synthetically validated | 0.000 µm | 0.411 | −2.773 µm |

Overlay residual is the alignment score. Device IoU measures print fidelity, not alignment. Fiducials stay in the run as control measurements and are left out of these collective scores. Review images carry a scale bar, a color key, and the main metrics under the field of view.

On the synthetic freeform demo, the extracted printed mask fills narrow gaps, so IoU and CD sit lower than on the experimental runs. Overlay residual is the production alignment score. After contour refinement it is not an independent registration check, and the synthetic median can read 0.000 µm. Independent synthetic pose error is in [docs/validation](docs/validation/README.md). Representative report subsets are in [docs/reports](docs/reports/README.md).

## What it does

1. Detect cross-in-box fiducials when they are present, or register from structure contours when they are missing or weak.
2. Warp the microscope image into GDS coordinates.
3. Measure overlay residual, edge placement, printed-mask XOR/IoU, optional CD/gap bias, and fab rules such as min thickness, min gap, and min radius.
4. Write `loop_handoff.json` for a downstream performance estimate or design update.

The pipeline is deterministic.

```
layout / GDS  →  fabrication  →  microscope image  →  optgdsmet  →  metrics + printed GDS  →  iterate
```

## Use cases

- Compare an inverse-designed or topology-optimized print with the GDS after SEM or optical imaging.
- Check whether a process change moved overlay, linewidth, or gap.
- Run the same compare path on a synthetic SEM or phase-contrast image when a redistributable lab dataset is not available.
- Hand `loop_handoff.json` to a later simulation or design-update step.

## Quickstart

Requires Python 3.11 or later. The public demo is synthetic.

```bash
uv sync --extra dev
uv run optgdsmet run \
  --image examples/synthetic/img_sem.png \
  --gds examples/synthetic/design.gds \
  --config examples/synthetic/config.yaml \
  --out out/synth_sem_demo \
  --enable-cd
```

Phase-contrast demo:

```bash
uv run optgdsmet run \
  --image examples/synthetic/img_phase.png \
  --gds examples/synthetic/design.gds \
  --config examples/synthetic/config.yaml \
  --out out/synth_phase_demo \
  --enable-cd
```

Regenerate the synthetic assets:

```bash
uv sync --extra dev --extra synth
uv run optgdsmet generate-synthetic --out examples/synthetic --seed 7
```

GUI:

```bash
uv sync --extra gui
uv run optgdsmet-gui --host 127.0.0.1 --port 8050
```

Open `http://127.0.0.1:8050`, then load the SEM or phase-contrast demo.

A successful run writes `out/synth_sem_demo/qc/qc_overlay.png`, metrics CSVs, a printed GDS, and `loop_handoff.json`. The warped working image stays unannotated so later metrology still sees the raw pixels.

## Python API

```python
from pathlib import Path
from optgdsmet.pipeline import AnalysisRequest, run_analysis

result = run_analysis(
    AnalysisRequest(
        image=Path("examples/synthetic/img_sem.png"),
        gds=Path("examples/synthetic/design.gds"),
        config=Path("examples/synthetic/config.yaml"),
        out=Path("out/synth_sem_demo"),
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
| `examples/synthetic/img_sem.png` | Synthetic SEM image with three cross-in-box fiducials |
| `examples/synthetic/img_phase.png` | Synthetic phase-contrast image of the same layout |
| `examples/synthetic/design.gds` | Original freeform layout used by the synthetic demo |
| `examples/synthetic/config.yaml` | Detection and raster settings for the synthetic demo |
| `examples/synthetic/fiducials_gds.csv` | Nominal fiducial centers in GDS microns |

See [examples/README.md](examples/README.md).

## Evidence, modalities, and assumptions

| Capability | Evidence |
| --- | --- |
| Align a laboratory SEM or optical image to a freeform GDS using three cross-in-box fiducials, then contour-refine | Experimentally demonstrated |
| Register a synthetic SEM image with or without fiducials | Synthetically validated |
| Extract a printed mask and report overlay, IoU, edge bias, and optional CD/gap | Experimentally demonstrated on the lab images; synthetically validated on the public demo |
| Feed `loop_handoff.json` into a later simulation or design update | The file contract is implemented; the downstream simulation is user-supplied |
| Absolute CD accuracy on freeform curves | CD sampling looks for straight sites, so freeform curves are better judged with overlay, IoU, edge bias, and fab-rule maps |

Supported microscope inputs are 8-bit SEM and optical / phase-contrast images. The layout is a GDS with optional cross-in-box fiducials. Three marks at top-left, bottom-left, and bottom-right give a coarse pose; contour matching can register the structure when marks are missing or weak.

The pipeline assumes the image and GDS show the same structure, the config pixel size is close enough for rasterization, and the printed features have enough local contrast to detect edges. It does not model the lithography process, and it does not replace a calibrated CD-SEM recipe.

## Metrics

Metric names, units, and sign conventions are in [SPEC.md](SPEC.md). Use overlay residual to judge alignment. Use IoU, edge bias, CD, gap, and the fab-rule mins to judge the print against the design. Headline IoU in `metrics_summary.csv` and `loop_handoff.json` is the device score. `compare_metrics.csv` keeps the full-layout IoU, including fiducials.

## Limitations

The working grid follows the config pixel size: 25 nm/px on the experimental lab runs, and about 77 nm/px on the public synthetic demo. SEM edge bloom and contour noise keep overlay p95 above the median. Printed GDS outlines currently drop holes, so hole-area and print fab-rule checks use `printed_mask.png`. CD and gap sampling look for straight rectangular sites, so freeform curves are covered more completely by overlay, IoU, edge bias, and the fab-rule maps than by the CD table.

## Provenance

The experimental figures and reports are derived from laboratory SEM and optical images of a fabricated structure. The raw images and the corresponding layout are not redistributed. The public demo is synthetic: original freeform geometry, rendered SEM and phase-contrast images, and a matching GDS. Redistribution permission for the raw laboratory files is not established, so those files are omitted from the public example.

## Documentation

- [notebooks/00_setup_and_quickstart.ipynb](notebooks/00_setup_and_quickstart.ipynb) — install and run the synthetic SEM demo
- [notebooks/01_stage_by_stage_pipeline.ipynb](notebooks/01_stage_by_stage_pipeline.ipynb) — detection, registration, compare, CD
- [notebooks/02_interpreting_outputs_and_tuning.ipynb](notebooks/02_interpreting_outputs_and_tuning.ipynb) — how to read overlay, IoU, and CD outputs
- [SPEC.md](SPEC.md) — flags, metrics, units, sign conventions, and file contracts
- [docs/reports](docs/reports/README.md) — representative report subsets from actual runs
- [docs/validation](docs/validation/README.md) — synthetic sweep, independent registration checks, and locked nominal limits
- [docs/optgdsmet-overview.pdf](docs/optgdsmet-overview.pdf) — short overview deck

## Citation

If you use optgdsmet, please cite it via [CITATION.cff](CITATION.cff). License: Apache-2.0.
