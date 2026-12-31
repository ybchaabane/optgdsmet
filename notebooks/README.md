# Notebooks

Runnable tutorials for `optgdsmet`, the microscope-to-GDS compare step for integrated-optics design loops.

1. `00_setup_and_quickstart.ipynb` — install, run the synthetic SEM demo, inspect the overlay and handoff.
2. `01_stage_by_stage_pipeline.ipynb` — detection, registration, compare, and CD as separate steps.
3. `02_interpreting_outputs_and_tuning.ipynb` — how to read overlay residual, IoU, CD bias, fab-rule mins, and common flags.

Open the notebooks from the repository root. First install:

```bash
uv sync --extra dev
```

The public notebooks use `examples/synthetic/`.
