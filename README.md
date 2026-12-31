# optgdsmet

Align a microscope image to a GDS layout, compare the fabricated geometry with the design, and write a stable handoff for the next stage of a design → fab → image → compare loop.

![SEM demo overlay: design contours on the aligned microscope image](docs/figures/sem_overlay.png)

On the SEM demo, the design overlay lands on the printed structure. Median overlay residual is 0.137 µm. IoU against the design is 0.54, which measures print fidelity rather than alignment.

## What it does

1. Detect cross-in-box fiducials when they are present, or register from structure contours when they are missing or weak.
2. Warp the microscope image into GDS coordinates.
3. Measure overlay residual, edge placement, printed-mask XOR/IoU, and optional CD/gap bias.
4. Write `loop_handoff.json` for a downstream performance estimate or design update.

The pipeline is deterministic. Simulation remains a user-supplied next stage.

```
layout / GDS  →  fabrication  →  microscope image  →  optgdsmet  →  metrics + printed GDS  →  iterate
```

## Quickstart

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

A successful run writes `out/sem_demo/qc/qc_overlay.png`, metrics CSVs, a printed GDS, and `loop_handoff.json`.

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

Optional extra: `uv sync --extra synth` then `uv run optgdsmet generate-synthetic --out out/synthetic` for a paired synthetic GDS plus SEM and phase-contrast images.

## Citation

If you use optgdsmet, please cite it via [CITATION.cff](CITATION.cff). License: Apache-2.0.
