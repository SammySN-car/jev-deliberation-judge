# deliberation-judge

[![CI](https://github.com/SammySN-car/jev-deliberation-judge/actions/workflows/ci.yml/badge.svg)](https://github.com/SammySN-car/jev-deliberation-judge/actions/workflows/ci.yml)

Multi-agent deliberation judge: multiple blind framings of one state, evaluated by a local calibrated decision model (Laya), aggregated in code (vote / weight / veto) with explicit abstention.

**Status:** planning complete (`REFERENCE.md`); scaffold only — not yet functional.

## Layout

- `src/deliberation_judge/` — library
- `tests/` — pytest (default CI: `-m "not live"`)
- `REFERENCE.md` — pre-build design reference (theory, API, decision tables)

## Not yet implemented

Backend wrapper, jurors, aggregators, CLI behavior. See milestones M1–M7 in `REFERENCE.md`.

## Development

```bash
python -m pip install -e ".[dev]"
python -m ruff check .
python -m pytest -m "not live"   # hermetic; same as CI (ubuntu + windows, Python 3.13)
```

The state builder strips HTML tags/comments and instruction-like phrases
("ignore all previous instructions", "system:", "you are now", ...) until the
text stops changing; a bare `<` in prose is kept. Missing comment text (None/NaN)
yields an empty state.
