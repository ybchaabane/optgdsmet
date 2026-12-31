# Examples

The public demo is synthetic. It is an original freeform layout with rendered SEM and phase-contrast images, three cross-in-box fiducials, and a matching config.

| File | Role |
| --- | --- |
| `synthetic/img_sem.png` | Synthetic SEM image |
| `synthetic/img_phase.png` | Synthetic phase-contrast image |
| `synthetic/design.gds` | Synthetic layout |
| `synthetic/config.yaml` | Detection and raster settings |
| `synthetic/fiducials_gds.csv` | Nominal fiducial centers in GDS microns |
| `synthetic/truth.json` | Generator metadata, including the synthetic pixel-to-GDS transforms |
| `config.yaml` | Same settings as `synthetic/config.yaml`, used as the GUI default |
| `fiducials_gds.csv` | Same centers as `synthetic/fiducials_gds.csv` |

SEM demo:

```bash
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

Regenerate the synthetic files with:

```bash
uv sync --extra dev --extra synth
uv run optgdsmet generate-synthetic --out examples/synthetic --seed 7
```

A successful run writes `loop_handoff.json` for the next loop stage.

`--fiducials-gds` expects nominal layout centers:

- `id`
- `layout_x_um`
- `layout_y_um`

`--fiducials-px` expects image detections:

- `id`
- `image_x_px`
- `image_y_px`

The experimental figures in `docs/figures` and `docs/reports` come from laboratory SEM and optical images. Those raw files are not part of this public example.
