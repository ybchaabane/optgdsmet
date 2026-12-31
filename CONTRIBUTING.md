# Contributing

Bug reports and focused pull requests are welcome. Use the general issue template for bugs, questions, and suggested changes.

## Setup

```bash
uv sync --extra dev --extra gui --extra synth
uv run pytest
```

## Checks

- Keep the public CLI and `loop_handoff.json` contract stable unless the change is intentional and documented.
- Add or update tests for registration, metrology, or CLI behavior that you change.
- Run `uv run ruff check src tests` and `uv run pytest` before opening a pull request.

## Demos

Use the synthetic assets in `examples/synthetic/`. Do not commit run outputs; write them under `out/`. Representative report subsets belong in `docs/reports/` and should be copied from actual runs.
