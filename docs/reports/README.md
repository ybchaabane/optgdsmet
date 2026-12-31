# Representative reports

These files are copied from actual pipeline runs. They are a subset of each run, not a full output tree.

| Directory | Source | Evidence class |
| --- | --- | --- |
| `experimental_sem/` | Laboratory SEM image aligned to the fabricated layout | Experimentally demonstrated |
| `experimental_optical/` | Laboratory optical image of the same structure | Experimentally demonstrated |
| `synthetic_sem/` | Public synthetic SEM demo | Synthetically validated |
| `synthetic_phase/` | Public synthetic phase-contrast demo | Synthetically validated |

Each directory contains the review overlay, `metrics_summary.csv`, `loop_handoff.json`, compare metrics, and the registration transform.

Regenerate the public synthetic reports with:

```bash
uv run optgdsmet run \
  --image examples/synthetic/img_sem.png \
  --gds examples/synthetic/design.gds \
  --config examples/synthetic/config.yaml \
  --out out/synth_sem_demo \
  --enable-cd
```

The experimental reports come from private lab inputs. The raw images and layout are not redistributed.
