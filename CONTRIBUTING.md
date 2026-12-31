# Contributing

Bug reports and focused pull requests are welcome. Use the general issue template for bugs, questions, and suggested changes.

## Setup

```bash
uv sync --extra dev --extra gui
uv run pytest
```

## Checks

- Keep the public CLI and `loop_handoff.json` contract stable unless the change is intentional and documented.
- Add or update tests for registration, metrology, or CLI behavior that you change.
- Run `uv run ruff check src tests` and `uv run pytest` before opening a pull request.

## Demos

Use the cropped assets in `examples/`. Do not commit run outputs; write them under `out/`.
