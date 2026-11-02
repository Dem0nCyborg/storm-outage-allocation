# Beyond Point Forecasts
### Does predicting a *range* of storm outages lead to better crew placement than predicting a number?

CS535 Machine Learning 1 · Saumya Desai · Chandan Bhopi · Pranjali Chavan

> Work in progress. The portfolio README (demo GIF, results) comes in Phase 9.

## Setup

```bash
# Python 3.11 + uv (https://docs.astral.sh/uv/)
uv sync                    # creates .venv from pyproject.toml / uv.lock
uv run pre-commit install
make test                  # should pass on a fresh clone
```

**macOS:** LightGBM needs OpenMP, which macOS doesn't ship. Run `brew install libomp` once,
or importing LightGBM fails with `Library not loaded: @rpath/libomp.dylib`.

Phase 3 adds PyTorch: `uv add torch` (on the GPU machine, pick the CUDA build that matches its driver).

## Phase 0: data

| Source | How | Lands in |
|---|---|---|
| EAGLE-I outages 2019–2024 + `coverage_history.csv` | **Manual, via Globus** (DOIs: umbrella `doi.ccs.ornl.gov/ui/doi/436`, 2014–2022 `…/435`; 2023/2024 are separate OSTI records) | `data/raw/eaglei/` |
| NOAA Storm Events details 2019–2024 | `make noaa` | `data/raw/noaa/` |
| Census TIGER/Line 2023 counties | `make tiger` | `data/raw/geo/` |

Then:

```bash
make convert-eaglei   # CSV -> per-year parquet with normalized columns
make sanity           # text report; plots are in notebooks/01_data_sanity.ipynb
```

**Gate:** the Hurricane Isaias plot (Aug 2020, Monmouth/Ocean/Bergen NJ) must show a clear wall of outages on Aug 4. If it doesn't, debug before starting Phase 1.

## Layout

`src/outage/` holds all code that gets rerun; `notebooks/` is for looking only. `config/` holds YAML validated by pydantic (`src/outage/config.py`). `data/` and `models/` are git-ignored. See `docs/decisions.md` for every non-obvious choice.

## Conventions
- `main` is protected; work on `feat/<thing>` branches; one GitHub Issue per phase.
- Conventional commits: `feat:`, `fix:`, `data:`, `docs:`, `exp:`.
- No merge to `main` without one teammate's approval.
