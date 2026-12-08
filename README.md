# Beyond Point Forecasts
### Does predicting a *range* of storm outages lead to better repair-crew placement than predicting a number?

CS535 Machine Learning 1 · Rutgers University · Saumya Desai · Chandan Bhopi · Pranjali Chavan

![Tropical Storm Isaias (Aug 2020) playing back over New Jersey, New York and Pennsylvania: county outage share and total customers out](docs/img/isaias_playback.gif)

*Tropical Storm Isaias, August 2020: share of each county's customers without power, every hour,
with total customers out below (from the MP4 that `make figures` writes). Interactive versions of four storms are in
[`results/figures/playback/`](results/figures/playback/).*

## TL;DR

Utilities place storm repair crews before a storm lands, usually from one predicted outage number
per county. We built a probabilistic forecaster (a quantile LightGBM ensemble with conformal
recalibration, a PyTorch CNN over weather grids, and a Gaussian copula linking counties) from six
years of DOE county outage data for New Jersey, New York and Pennsylvania. We then tested whether
the richer forecast places crews better. Every policy gets the same optimizer, storms and crew
budget; only the forecast changes. Each plan is scored by **regret**: the extra customer-hours
lost compared with the best plan in hindsight, over 229 validation storms (2023) and 237 test
storms (2024).

**What we found (2024 test year, 95% storm-bootstrap intervals):**

- **A forecast beats planning by county size by about a third.** The LightGBM point plan has
  33.0% less regret than placing crews by customer share [−42.1, −20.1], in all 30 sensitivity
  settings.
- **If every crew must be placed before the storm, a range ties the best single number.** The
  distributional plan's regret is 1.2% lower than the LightGBM point plan's [−11.9, +9.6]: no
  clear difference, at any budget. Against its own median (the same model with the uncertainty
  removed), the range wins when crews are scarce: −12.6% at a quarter of the needed crews,
  shrinking to −3.6% at 4×. That gap appears on 2024 only, not on 2023.
- **The big gain comes from planning to hold crews back.** If the plan may keep a reserve and send
  it once the peaks are known (a late crew is worth half an early one), regret falls by 52.5%
  against the LightGBM point plan [−60.5, −43.1]. This holds in all 30 settings in both years.
  Most of that comes from holding back itself: a no-forecast "wait and see" rule gets close, and
  the forecast adds a further 4.0% [−8.8, −0.4], up to 8.4% when crews are plentiful.
- **Modelling which counties are hit together (the copula) gives more realistic storm scenarios
  but changed no crew decision.** We showed before running that, with crews placed in advance,
  it could not (see [Design note](#a-design-note-why-the-copula-needed-a-recourse-stage)).

Full tables: [`docs/results.md`](docs/results.md). Every choice, with the alternatives
rejected: [`docs/decisions.md`](docs/decisions.md).

## The result in one chart

![Regret of each crew plan against the crew budget, 2024: with every crew placed in advance the forecast plans bunch together; with crews held back the distributional plan and wait-and-see are far below the point forecast](results/figures/eval/money_chart_test.png)

Left: every crew placed before the storm. Right: crews may be held back. The lower panels show the
distributional plan's change in regret against each reference, with its 95% interval. Same chart
for 2023: [`money_chart_val.png`](results/figures/eval/money_chart_val.png).

**Table: total regret, % above the hindsight plan** (headline setting: elasticity 0.6, budget 1×
the storm's need at the forecast median, Cox PH restoration hours; lower is better)

| policy | 2023 (229 storms) | 2024 (237 storms) |
|---|---|---|
| Population share | 65.9 [50.5, 78.9] | 57.6 [42.5, 73.5] |
| LightGBM point forecast | 41.0 [29.4, 52.2] | 38.6 [30.2, 47.9] |
| Forecast median (a number) | 42.6 [29.7, 55.6] | 41.1 [31.7, 52.1] |
| Distribution with copula, all placed before | 43.2 [33.1, 52.9] | 38.1 [30.7, 46.1] |
| Wait and see (no forecast, hold every crew) | 20.1 [16.5, 22.6] | 19.1 [16.5, 21.0] |
| **Distribution with copula, crews may be held back** | **19.2 [16.1, 21.5]** | **18.3 [15.9, 20.5]** |

Storms differ a lot, so these level intervals overlap. The paired gaps in
[`docs/results.md`](docs/results.md) (Table 6) are what separate the policies.

### One storm, five plans

![Storm 20240809_01: actual peak outage, the hindsight plan, the LightGBM point plan sending a large share to one small county, the distributional plan spreading crews along the hit corridor, and the hold-back plan](results/figures/eval/crew_map_2024_won_20240809_01.png)

A 27-county strong-wind storm in August 2024. LightGBM sends a large share of the crews to one
small county at the south end (regret 114.9%). The distributional plan spreads them along the
corridor that was actually hit (39.1%), and holding 77% back gives 21.7%. The opposite case,
where spreading cost the range, is
[`crew_map_2024_lost_20240109_07.png`](results/figures/eval/crew_map_2024_lost_20240109_07.png).

## What's here

| Stage | What it does | Tech |
|---|---|---|
| Data pipeline | ~150M EAGLE-I outage rows (2019–2024) → a rebuilt 15-minute grid for 150 counties (31.5M rows) → 1,509 storms and 18,129 storm-county rows | DuckDB, pandas, GeoPandas |
| Point forecast | Peak share of customers out per county, 35 features, against county-history and previous-storm baselines | LightGBM, SHAP |
| Probabilistic forecast | 8 quantiles, 5-seed ensemble, conformal recalibration | LightGBM |
| Spatial model | 9×9 ERA5 weather patches (10 channels) plus tabular features, with a no-patch control network | PyTorch |
| Joint scenarios | Gaussian copula with distance decay, 0.46·exp(−d / 116 km); 1,000 scenarios per storm | SciPy |
| Restoration | Hours from peak to 95% restored, with right censoring; six models compared, Cox PH chosen | lifelines |
| Decision layer | Customer-hours damage model; exact convex allocation; two-stage recourse; hindsight oracle | NumPy, SciPy (SLSQP) |
| Evaluation | Paired storm bootstrap, Wilcoxon, a 30-setting robustness grid, failure hypotheses tested once | SciPy |
| Demo | US → state zoom, storm playback, per-county forecast ranges against actuals, six crew plans side by side | Vite, React, TypeScript, d3-geo, GSAP, three.js |

### Forecast quality (2024, held out)

| forecast | CRPS (lower is better) | 80% interval covers |
|---|---|---|
| LightGBM point forecast, log target (CRPS = MAE) | 2.460 | — |
| County storm history | 2.068 | 76.9% |
| **Quantile LightGBM, 5 seeds + conformal (used downstream)** | **1.892** | **78.8%** |
| CNN on weather grids, 5 seeds + conformal | 1.871 | 80.2% |

The distributional forecast's CRPS is 23.1% lower than the point model's (21.7% on 2023). Overall,
the CNN is no different from LightGBM (−1.1%, not significant), but it is clearly better on the
largest 10% of outages (−10.3%) and is the best calibrated.

## A design note: why the copula needed a recourse stage

The original plan was to place every crew in advance by minimizing expected customer-hours, and to
show that the copula (counties hit together) beats treating counties as independent. Before
running anything we noticed this test could not work. Each county's damage depends only on its
own outage and its own crews, and the average of a sum is the sum of averages. So the best
advance plan depends only on each county's own forecast distribution, never on which counties are
hit together: the copula ablation would be null by construction, not by evidence. We kept that
version as the headline (does a range beat a number?) and added a recourse mode, where a reserve
is sent after the peaks are known, so that joint hits can matter. The null result for the
placed-in-advance copula was written down before any regret was computed
([`docs/decisions.md`](docs/decisions.md), Phase 6).

## How the test year was kept honest

- **Time split by storm:** 2019–2022 trains, 2023 validates (every choice is made there), 2024 is
  the test year. A storm is never split across sets.
- **Choices are fixed before results are seen.** Each phase's design is logged first; any change
  made after a 2023 result is logged as a deviation.
- **One look at 2024 per phase:** each `make final-*` target runs once with frozen settings and
  refuses a second run without `--rerun`. Nothing was changed after a 2024 number was seen.
- **Leakage tests:** features may only use data from before the issue time (`tests/test_leakage.py`).
- **Failure analysis declared in advance:** five hypotheses about why the range loses were fixed on
  2023 and tested once on 2024 (Spearman, Holm-corrected). 2 of 5 held. The range loses where the
  median already pointed at the right counties; holding back loses when the outage lands in one or
  two counties. Neither is visible before the storm.

## Limitations

- **Storm-time weather is a "perfect forecast":** the model sees observed reanalysis for the storm
  window, which overstates real-world skill. A pre-storm-only model measures what the weather
  forecast adds.
- **Crew effectiveness is assumed:** the elasticity of restoration time to crews cannot be
  estimated from EAGLE-I. It is swept over 0.4 / 0.6 / 0.8, and conclusions are stated only where
  they hold across the sweep.
- **Scope:** three states, and only outages tied to a NOAA-reported storm. 40% of county-days with
  at least 5% of customers out fall outside every storm window. EAGLE-I has no data from
  13 Nov to 31 Dec 2022, so Winter Storm Elliott is out of scope.
- **Modelled customer-hours:** the decision layer's customer-hours come from a damage model, not
  from observed restorations.

## Live demo

![Demo app: the 9 August 2024 strong-wind storm, with the outage map, each county's forecast range against the actual peak, playback timeline and six crew plans with customer-hours counters](docs/img/demo.png)

*The 9 August 2024 storm from the held-out test year, a day into playback.*

A static web app that never fits or runs a model; it reads files precomputed from the stored
results. Pick New Jersey, New York or Pennsylvania, zoom in, choose a 2023 or 2024 storm, and play
it back. You see each county's forecast range against the actual outage, and six crew plans with
customer-hours counters (modelled, and labelled so). Click any county or plan for a plain-language
explanation built from that storm's numbers. Details: [`app/README.md`](app/README.md).

```bash
make demo-data   # once, on the machine with the trained models: writes app/public/data/
make app         # builds and serves http://localhost:4173 (Node 20+)
```

## Run it yourself

```bash
# Python 3.11 + uv (https://docs.astral.sh/uv/)
uv sync
uv run pre-commit install
make test                # full suite; the PyTorch tests run in a second process
```

**macOS:** LightGBM needs OpenMP: run `brew install libomp` once.

Data (not committed):

| Source | How | Lands in |
|---|---|---|
| EAGLE-I outages 2019–2024 + `coverage_history.csv` | Manual, via Globus (umbrella DOI `doi.ccs.ornl.gov/ui/doi/436`; 2023 and 2024 are separate OSTI records) | `data/raw/eaglei/` |
| NOAA Storm Events, Census TIGER/Line 2023 counties | `make download` | `data/raw/` |
| Hourly weather per county (Open-Meteo) | `make weather` (resumable, ~2 h) | `data/raw/weather/` |
| ERA5 weather grids, for the CNN only (Copernicus CDS, `~/.cdsapirc`) | `make era5` then `make grids` (overnight) | `data/raw/era5/` |

Then, in order:

```bash
make convert-eaglei sanity data    # parquet, sanity report, the modeling panel
make train eval figures            # Phase 2-3 models on 2019-2022, scored on 2023
make cnn copula restoration decision failure
make results                       # every table with storm intervals -> docs/results.md
```

The one-time 2024 tests are `make final-dist`, `final-copula`, `final-restoration`,
`final-decision` and `final-failure`; each refuses a second run. Every target has a one-line
description in the [`Makefile`](Makefile).

## Layout

```
src/outage/      data/  features/  models/  decision/  evaluation/  viz/  demo/
config/          YAML for every setting, validated with pydantic
scripts/         thin command-line wrappers over src/
tests/           pytest; tests/torch/ runs in its own process
results/         committed metrics and figures
docs/            decisions.md (decision log), results.md (generated tables)
app/             the demo (Vite + React + TypeScript)
```

## What we would do next

- Use archived weather *forecasts* instead of observed reanalysis, to measure real-world skill.
- Estimate crew effectiveness instead of assuming it, for example from mutual-aid periods when
  crews left neighbouring regions for a major disaster.
- Look for a signal known before the storm that says when to trust the range less. The failure
  analysis found the mechanism but no such signal.
- Add more states; the pipeline is state-agnostic once EAGLE-I coverage is checked.

## License

MIT. Data: DOE/ORNL EAGLE-I, NOAA Storm Events, U.S. Census TIGER/Line, Open-Meteo, Copernicus
ERA5. Each is subject to its own terms.
