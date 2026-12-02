# Decision log

One entry per non-obvious choice. Newest at the top. The report's methodology section is this file reorganized.

Template:

```
## YYYY-MM-DD — <decision>
What we chose and why. Numbers if any (rows excluded, % of data).
Alternative considered: ... and why not.
```

---

## 2026-11-30 — Phase 9 live demo: a static web app instead of Streamlit, fed by precomputed JSON (`config/demo.yaml`, `src/outage/demo/export.py`, `make demo-data`)
Logged before any app code is written.

**Framework (deviation from roadmap 13.2, which locked Streamlit).** The demo is a static web
app: Vite + React + TypeScript; d3-geo drawing the US, state and county maps as SVG; GSAP for
the camera zoom into a state and the storm playback timeline; Motion for component transitions;
three.js loaded only for an optional 3D view of the counties; Lenis only on the scrolling "how it
works" section under the app. Why: Streamlit reruns the script and redraws the page on every
interaction, so an animated, interruptible zoom or a 60 fps playback is not possible; Community
Cloud puts idle apps to sleep (a cold start in front of an audience); and nothing needs Python
at runtime once everything is precomputed. Alternative considered: a Streamlit wrapper around
the same page as a custom component: still an iframe inside Streamlit's frame with the cold
start; kept only as a fallback. `make app` builds the page and serves it locally; hosting is
decided later (any static host, from a private repo too).

**Data.** The app never fits, samples or optimizes. `make demo-data` (on the machine with the
models) writes JSON to `app/public/data/`: JSON rather than the roadmap's parquet because the
browser reads it natively (parquet would need a ~1 MB WebAssembly reader). What it holds:
- every storm of the decision blocks (2+ counties): 2023 (validation) and 2024 (test, labelled
  "held out" in the app);
- per county: the Phase 3 declared marginal's quantiles (`lgbmq_full_log_qavg_cp`, the ones
  Phase 6 used; the app shows 5-95% with 25-75% inside and the median), the LightGBM point
  forecast, the actual peak and the actual outage every 15 minutes (EAGLE-I grid, storm window
  of `config/targets.yaml`, missing kept as missing);
- the storm-total forecast range: quantiles of the storm total over the 1,000 copula scenarios
  of Phase 6 (same seed);
- plans, recomputed with the Phase 6 code and inputs at e = 0.6, `cox_ph`, recourse value 0.5,
  truth = model hours (the Phase 6 main run), at all five budget shares: hindsight (reference),
  `dist_copula` pre-positioned ("our forecast range"), `point_lgbm` and `population` ("standard
  plans"), `dist_copula` with recourse ("our range, holding crews back"), `wait_and_see`. Per
  county: crews placed, crews sent after the peaks, modelled restoration hours, customer-hours.
  **Check:** every plan's regret must equal the stored `decision_regret_{val,test}` row (to
  1e-6 percentage points), and the reserve share and budget too; the export stops otherwise.
  *Amended after the first run:* one hold-back plan (20230401_01, budget share 4,
  `dist_copula` with recourse) came out 7e-6 pp from the stored value (25.186498 vs 25.186491,
  relative 3e-7): SLSQP stops at ftol 1e-10, so a rerun can land a hair apart; the
  pre-positioned plans are exact. The check now uses the Phase 7 crew-map rule,
  `isclose(rtol 1e-6, atol 1e-6)`, collects every gap rather than stopping at the first, and
  writes the largest gaps to `manifest.json`. A verification tolerance, not a model setting.

**Customer-hour counters are modelled, and labelled so.** They are the Phase 6 damage model:
county c loses O_c x hours_c (actual peak customers out x modelled restoration hours given the
crews at work). The app plays each county back as O_c customers out from its observed peak time
(the 15-minute slot of the largest value inside its label window) for hours_c hours, so the
counters reach exactly the Phase 6 customer-hours at the end (checked in the export). The
actual outage curve on the map is observed data; the counters are not.
*Amended after the first run:* the first export searched each county's whole label window for
its peak slot and so sometimes found a later, unrelated outage (a third of counties off by more
than 0.1 pp, up to 65 pp). The peak time now comes from Phase 1 (`labels.parquet`, searched from
the label start to a few hours after the last event), whose peaks equal the panel's exactly;
the export stops unless the series at that time equals the panel's peak for every county.

**2024.** Nothing is tuned or chosen in this phase; the app re-displays stored results, with the
year shown on every storm. Storm lists, layout and defaults were decided without looking at
individual 2024 storms.

**App.** Plan colours are the report figures' (validated all pairs on both themes): our range
blue (both modes, the hold-back plan marked by its label and a hatched key), LightGBM orange,
hold-everything-back aqua, population grey; the actual outage and the hindsight plan in the text
colour. The US view's headline is computed in the browser from each storm's exported damages
(sum of excess over the hindsight plan / sum of the hindsight plan) and equals Phase 7's total
regret (2024: 57.6, 38.6, 38.1, 19.1, 18.3; checked against the exported files).

**Additions (2026-12-02).** The outage map uses the reference palette's magenta ramp (slot 5,
used by no plan; the grey ramp was hard to read), monotone in lightness in both themes. A 3D view
raises each storm county by its share out (square-root scale, labelled) in the same ramp. A "How
it works" page explains the method on one 2024 storm (20240809_01, the Phase 7 crew-map storm)
and quotes Phase 7's headline levels and money-chart gaps from `results.json`, which the export
copies from `eval_{levels,gaps}_{val,test}.parquet` (main run, headline setting) without
recomputing anything. Its first figure is a labelled illustration (two counties, one
prediction); every other figure is data.

**Explanations and follow-up questions (2026-12-02).** Clicking a county (row or map), a plan or
the storm totals opens a plain-language explanation built from that storm's exported numbers at
the current playback time (`app/src/lib/explain.ts`); no model is involved. Dotted-underlined
terms open definitions written from the project's results (`app/src/lib/glossary.ts`).
Optional "Ask a follow-up": a language model (Gemini; `GEMINI_MODEL` lists models in order,
default `gemini-3.5-flash-lite`, then `gemini-3.5-flash`, then `gemini-flash-lite-latest`; a busy model is skipped for 90 s and one
whose free daily quota is used up for an hour; 3.8 Flash was dropped after timeouts and a 20-a-day
free quota) answers through a local proxy that Vite runs under `make app` / `make app-dev`
(`app/server/ask.ts`). The key is read on the server side from the git-ignored `.env`. The model
is given only the explanation on screen and a fixed background, and every number in its answer
must appear there (`app/server/numbers.ts`); otherwise it is asked once more, then the answer is
refused. Verdicts computed from the data (accuracy, crews well placed or wasted) are part of the
explanation, so the model judges from them rather than doing arithmetic; the last four questions
and answers about the same item are sent as context. Answers are labelled as AI-written; the box is hidden without a key and the demo works
fully without it. Deviation: this is a live language-model call at runtime. None of the
project's forecasting or decision models run in the app. Also: plan counters are now driven by
each county's exported customer-hours and scaled so the end value equals the Phase 6 damage
exactly (the exported hours are rounded to 0.01 h, which had left gaps of up to ~100
customer-hours).

**Geometry.** States: TIGER 2023 counties dissolved by state (50 + DC), simplified to 0.02 deg
(~2 km); NJ, NY and PA from the study counties at 0.001 deg (~100 m), as are the 150 counties;
coordinates to 4 decimals. About 0.45 MB together before compression.

## 2026-11-30 — Phase 7 results: full evaluation and the one-time failure test (`docs/results.md`, `failure_final_summary_test.parquet`)
Run on Chandan's Mac after the design (`6f879c4`) and the code (`c9af57f`) were pushed:
`make test` (359 + 19 passed), `make results`, `make failure`, `make final-failure
ARGS=--rehearse` (largest gap to the stored 2023 files 0), `make final-failure` (once),
`make crew-maps`. Sections 1-6 of `docs/results.md` are identical to the development
workspace's. Nothing was changed after the 2024 numbers were seen.

**Intervals.** The recomputed percentage-point intervals and verdicts equal all 1,320 stored
Phase 6 ones in each year, so the levels and relative gaps sit on exactly Phase 6's resamples.
Headline, 2024 (total regret, % of the hindsight plan, 95% storm interval): population 57.6
[42.5, 73.5], `point_lgbm` 38.6 [30.2, 47.9], `point_median` 41.1 [31.7, 52.1], `dist_copula`
pre-positioned 38.1 [30.7, 46.1] (`dist_exact` 36.8 [29.2, 45.0]), `wait_and_see` 19.1 [16.5,
21.0], `dist_copula` with recourse **18.3 [15.9, 20.5]**. Levels overlap widely (storms differ
a lot); the paired gaps are what separate the policies:

| 2024, e = 0.6, `cox_ph`, budget share | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|
| dist_copula vs point_median, pre-positioned | **-12.6%** [-22.0, -2.4] | -9.6% | -7.2% | -5.0% | -3.6% |
| dist_copula vs point_lgbm, pre-positioned | +1.6% | -0.1% | -1.2% [-11.9, +9.6] | -0.2% | +0.4% |
| dist_copula vs wait_and_see, recourse | -0.4% | -2.0% | **-4.0%** [-8.8, -0.4] | **-6.0%** | **-8.4%** [-14.8, -2.6] |

(bold = interval excludes 0). The money chart shows both shapes: against its own median, the
range's advantage **widens as crews get scarcer** (the roadmap's figure-5 claim, on 2024; on
2023 there is no gap); against waiting, the forecast's advantage widens as crews get more
plentiful. Against LightGBM there is no gap at any budget. Fixed crew counts (5-80) give the
same picture.

**Wilcoxon with ties at 1e-9.** 70 (2023) and 46 (2024) of 1,320 p-values cross 0.05; 62 and 42
of them are a policy with recourse vs `wait_and_see`. Those stored Phase 6 p-values were
floating-point noise: with recourse the planner often holds every crew, and its plan then
differs from waiting by ~1e-12 in a consistent direction. Do not quote the Phase 6 Wilcoxon
p-values of those pairs; use `eval_wilcoxon_*.parquet`. No verdict changes (they are the
bootstrap's).

**By storm family** (share 1, relative gap and interval): no family pattern holds across the
years. Pre-positioned vs `point_lgbm`: convective +3.2% (2023, not clear) -> -8.1% [-14.5,
-2.9] (2024, clear); winter +31.6% [+0.9, +72.8] (2023, 16 storms, clear) -> +10.0% (2024, not
clear); wind not clear both years. With recourse vs waiting: the forecast's gain sits in wind
storms (-10.9% 2023 not clear, -10.1% [-16.5, -1.7] 2024 clear) and is about 0 in convective
storms on 2024. Small families (16-48 storms) give wide intervals; read as description.

**Failure analysis, 2024** (237 storms, headline setting). Pre-positioned `dist_copula` vs
`point_lgbm`: 103 lost / 126 won / 8 tied (2023: 112 / 112 / 5), and losses are 47% of the
customer-hour swings (2023: 71%); vs `point_median`: 103 / 130 / 4 (32%); with recourse vs
`wait_and_see`: 31 / 36 / 170 (12%). The declared hypotheses, one-sided Spearman, Holm over five:

| id | feature | expected | rho 2023 | rho 2024 | Holm p 2024 | holds |
|---|---|---|---|---|---|---|
| H1 | rank skill of the median (vs `point_median`) | + | +0.40 | **+0.36** | 6e-8 | **yes** |
| H2 | county spread (vs `point_median`) | - | -0.17 | -0.05 | 0.41 | no |
| H3 | rank-skill gap LightGBM - median (vs `point_lgbm`) | + | +0.28 | +0.13 | 0.086 | no |
| H4 | concentration of the actual outage (recourse vs waiting) | + | +0.21 | **+0.24** | 4e-4 | **yes** |
| H5 | log counties (recourse vs waiting) | + | +0.22 | +0.05 | 0.41 | no |

**2 of 5 hold; all five keep their sign.** H1 holds at every budget share and under both
restoration inputs (2024: +0.32 to +0.42 `cox_ph`, +0.18 to +0.32 `lgbm_log`); H4 holds and
grows with the budget on 2024 (+0.19 to +0.35), where on 2023 it faded (+0.22 -> +0.09). H3 is
significant before correction only (p 0.029). Reading:
- **Why the range loses (H1):** hedging spreads crews over the counties a wide forecast cannot
  rule out; where the median already points at the hit counties, that spread is pure cost, and
  where it does not, the hedge is what wins. Robust in both years.
- **Why holding back loses (H4):** the few crews the planner places early are wasted when the
  outage lands in one or two counties.
- **Neither can be used ahead of the storm:** both features need the actual outage. The two
  features known before the storm (forecast width H2, storm size H5) did not hold. So the
  failures are explained, but no pre-storm rule says when to trust the range less; that is
  the honest limit of this analysis.
- H3 (losing to LightGBM = LightGBM ranked better) points the same way on 2024 but too weakly to
  count.

**Crew maps** (rule from the design entry): 2023 lost `20230303_02`, won `20230807_01`; 2024
lost `20240109_07` (5 counties, high wind: the hindsight plan puts nearly every crew in one
county; LightGBM also leans there, regret 15.7%, while the distributional plan spreads them,
30.6%; holding back 99% gives 19.2%), won `20240809_01` (27 counties, strong wind: LightGBM
sends a large share to one small county at the south end, 114.9%; the distributional plan spreads
along the hit corridor, 39.1%; holding back 77% gives 21.7%). Each recomputed plan's regret
equals the stored Phase 6 value. These are the H1 mechanism in two pictures.

**Plain-language reading (for the report / team):** with storm-level 95% intervals, the Phase 6
conclusions stand: a forecast beats county size by about a third; if every crew must be placed
in advance, the uncertainty-aware plan ties the best single-number forecast and beats its own
median by up to 13% when crews are scarce (2024); letting the plan hold crews back halves the
excess customer-hours, and the forecast adds 4-8% over a no-forecast hold-back rule once crews
are not scarce. The range loses on storms where the median already pointed at the right
counties, and holding back loses when the outage is concentrated in a few counties; neither is
visible before the storm. 2024 has now been looked at six times, each with frozen settings.

---

## 2026-11-30 — Phase 7 full evaluation: choices fixed before any new view of 2024 (`config/report.yaml`)
Set before Phase 7 code touches the 2024 files. **Nothing in Phase 7 is fitted or chosen:**
every table and figure re-summarizes the stored results (`results/metrics/`); the models,
settings and verdicts of Phases 2-6 stand as logged. The one new 2024 analysis is the
failure-hypothesis test below, declared from 2023 and run once (`make final-failure`, with
`--rehearse` and a rerun guard like the earlier tests). 2024 has been looked at five times;
this is the sixth, with every choice fixed here.

**Headline setting** (single-number tables, failure analysis): Phase 6's, e = 0.6, budget share
1, `cox_ph`. Figures show the whole budget and elasticity range.

**Confidence intervals over storms (roadmap 11.2).** The same paired storm bootstrap as Phase 6
(2,000 resamples, seed 535, storms in sorted order, 95% percentile intervals), now also for each
policy's own total regret % (levels) and for relative gaps (model / reference - 1). Check: the
recomputed percentage-point intervals must equal the stored Phase 6 ones. The Wilcoxon p-values
are recomputed with |per-storm difference| < 1e-9 counted as a tie (the Phase 6 later fix) and
shown next to the stored ones; verdicts stay the bootstrap's.

**Outputs.** `make results` (results files only, seconds): `docs/results.md`, generated, with
every number in it coming from code; `results/metrics/eval_{levels,gaps,families,wilcoxon}_{val,test}.parquet`;
figures in `results/figures/eval/`:
1. Forecast quality: CRPS table (point / quantile / CNN / history, 2023 and 2024) and the
   existing calibration figures (`calibration_{val,test}.png`, unchanged).
2. Restoration: MAE, C-index, customer-hours bias (from the Phase 5 files).
3. **Money chart** (roadmap figure 5): total regret % vs budget share (log axis), 95% bands; left
   pre-positioned (population, point_median, point_lgbm, dist_copula, dist_exact), right
   recourse (point_lgbm, wait_and_see, dist_copula); under each, the relative gap of
   dist_copula vs point_lgbm and vs point_median (left), vs point_lgbm and wait_and_see
   (right), with intervals. 2024 is the headline figure; the same for 2023. Companion: the
   fixed 5-80 crew run (the roadmap's x axis).
4. Elasticity: the same gaps at e = 0.4 / 0.6 / 0.8, both restoration inputs.
5. **Regret by storm type:** NOAA types pooled into families by cause (convective =
   thunderstorm wind + tornado; wind = high + strong wind; winter = winter storm, heavy snow, ice
   storm, blizzard; tropical). A family with fewer than 10 storms in a block is shown with its
   count and no interval. 2023: 186 / 27 / 16 storms; 2024: 169 / 48 / 20; no tropical storms.
6. **Copula vs independence:** Phase 4 scores (variogram, energy, regional total) and the Phase
   6 regret gap by budget share in both modes, both years.
7. Verdict consistency: every 2023 vs 2024 relative gap of the 1,320 Phase 6 comparisons.
8. Crew maps (`make crew-maps`, needs the models): one storm per year where dist_copula lost
   most to point_lgbm in customer-hours (pre-positioned, headline setting), one where it won
   most: actual outage, oracle, point_lgbm and dist_copula placements, recourse placement.
   Chosen by that rule, for illustration only.
Colors follow the policy in every figure (dist_copula blue, point_lgbm orange, wait_and_see
aqua; references in greys told apart by marker and legend), validated for colour-vision
deficiency.

**Failure analysis (roadmap 11.3).** Loss = a storm where the model's regret (% of oracle)
exceeds the reference's by more than 1e-9 points, at the headline setting. Three comparisons:
dist_copula vs point_lgbm and vs point_median (pre-positioned), dist_copula vs wait_and_see
(recourse). Descriptive: share of losses and mean gap by storm family, season, dominant state,
size group, both years. Per-storm features (forecast and truth of the block's own files):
log counties, log customers out, rank skill of the median (Spearman of actual vs median customers
out over the storm's counties; 3+ counties), the same for LightGBM and their gap, county spread
(median over counties of log((q90 + 1e-4) / (q50 + 1e-4))), surprise (log of actual over median
total), concentration of the actual outage (n x sum of squared county shares: 1 = even, n = one
county), the same for the median forecast.

2023 (headline setting, Spearman of the per-storm regret difference with each feature, 229
storms; `make failure`, `failure_*_val.parquet`): dist_copula vs point_lgbm 112 lost / 112 won / 5 tied, vs point_median 106 / 116 / 7,
recourse vs wait_and_see 31 / 26 / 172 (it holds every crew in 75% of storms). Of the 10 features
x 4 comparisons looked at (incl. dist_exact), these hold at every budget share and under both
restoration inputs, and are declared for the 2024 test:

| id | comparison | feature | direction | 2023 rho (share 1, one-sided p) | shares 0.25-4 |
|---|---|---|---|---|---|
| H1 | dist_copula - point_median, pre-positioned | rank skill of the median | + | +0.40 (p 4e-10) | +0.37 to +0.47 |
| H2 | dist_copula - point_median, pre-positioned | county spread | - | -0.17 (p 0.004) | -0.17 to -0.21 |
| H3 | dist_copula - point_lgbm, pre-positioned | rank skill gap (LightGBM - median) | + | +0.28 (p 1e-5) | +0.22 to +0.28 |
| H4 | dist_copula - wait_and_see, recourse | concentration of the actual outage | + | +0.21 (p 8e-4) | +0.09 to +0.26 |
| H5 | dist_copula - wait_and_see, recourse | log counties | + | +0.22 (p 4e-4) | +0.07 to +0.22 |

Readings to be tested: the range loses to its own median where the median already points at the
right counties, and wins where the forecasts are wide (hedging pays only under real
uncertainty); where it loses to LightGBM it is because LightGBM ranked the counties better, i.e.
the model, not the range; with recourse, the few crews placed early are wasted when the actual
outage is concentrated in a few counties, and on larger storms. Not declared: storm type,
season, state (no pattern on 2023 beyond counts of 30 or fewer), forecast surprise and the
point-vs-median total (weak, not stable across inputs). **Test:** one-sided Spearman per
hypothesis on 2024 at the headline setting, Holm over the five at 0.05; "holds" = Holm-adjusted p
< 0.05 (all five hold on 2023 after Holm, as they must: they were picked there). Also shown,
not tested: rho at the other budget shares and with `lgbm_log`. **Caveat:**
2024 totals by storm-size group were printed in the Phase 6 log, so H5 is not blind; H1-H4 use
features never computed on 2024. The roadmap's optional LLM step is not done: the hypotheses
come from 2023 and the mechanism, and the declared test is what makes this a method rather
than a story.
Alternative considered: describing 2024's failures directly. Not done: with ~10 features and a
few comparisons, something always "explains" the failures in-sample; the declared test is
what separates a pattern from noise.

---

## 2026-11-29 — Phase 6 2024 results (official run, `decision_final_summary_test.parquet`)
Run once on Chandan's Mac (`make final-decision`). **Rehearsal on the Mac first:** largest
relative gap in total regret 6.1e-7 vs the stored 2023 files (made in the dev workspace), but 1
of 1,320 verdicts differed, so the rehearsal stopped with an error as designed; the 2024 run
went ahead before that was looked at. The verdict: delta = 0.75 sensitivity, budget share 0.25,
`dist_copula` vs `dist_independent` with recourse; the interval's lower bound is -0.000 in the
workspace and +0.000 on the Mac, so "no clear difference" became "reference better" on
rounding. Not in the main run; every other number agrees within 6e-7. Also seen: Wilcoxon
p-values of near-tied comparisons differ more between the machines (0.075 vs 0.327 in that row),
because per-storm differences of ~1e-12 count as non-zero on one and as ties on the other. The
bootstrap verdicts (the declared test) are unaffected beyond that row; read the Wilcoxon p-values
of near-tied pairs with that caveat (later fix: count |difference| < 1e-9 as a tie).

237 storms of 2024 with 2+ counties (2,900 county rows); Phase 3-5 inputs refitted on
2019-2023; training constants as on 2023. Every recourse plan converged; smallest raw regret
-1.5e-11. Total regret, % of the oracle's customer-hours, e = 0.6, `cox_ph`:

| budget share | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|
| population | 29.0 | 42.1 | 57.6 | 74.7 | 90.0 |
| point_lgbm | 19.9 | 28.4 | 38.6 | 49.4 | 60.2 |
| point_median | 23.1 | 31.3 | 41.1 | 51.9 | 62.8 |
| dist_independent, pre-positioned | 20.1 | 28.3 | 38.1 | 49.4 | 60.6 |
| dist_copula, pre-positioned | 20.2 | 28.3 | 38.1 | 49.3 | 60.5 |
| dist_exact, pre-positioned | 19.4 | 27.4 | 36.8 | 47.7 | 58.6 |
| wait_and_see (no forecast) | 10.3 | 14.4 | 19.1 | 24.3 | 29.6 |
| dist_independent, recourse | 10.2 | 14.3 | 18.6 | 23.2 | 27.7 |
| dist_copula, recourse | 10.2 | 14.1 | 18.3 | 22.9 | 27.1 |

- **1,320 verdicts 2023 -> 2024: 1,042 same, 278 changed, 0 reversed** (main run: 660, 527
  same, 133 changed, 0 reversed). Changes: 98 not clear -> clear, 29 clear -> not clear, 2 not
  clear -> reference better, 4 reference better -> not clear.
- **Forecast vs population:** `point_lgbm` -26% to -36%, now clear in **30/30** (robust).
- **Pre-positioned, range vs number:** vs `point_lgbm` still **no clear difference in 30/30**
  (-5.0% to +3.1%). vs `point_median` (same model, uncertainty removed) the distributional plans
  are now **clearly better in 12/30** (-2.7% to -14.9%), and the gap is largest when crews are
  scarce: -11% to -15% at budget share 0.25 (clear in all 6), -3% to -5% at share 4 (not clear).
  So on 2024 the roadmap's "uncertainty matters more when crews are scarce" holds against the
  forecast's own median, but not against the separately trained point model. The 4 settings
  where `point_lgbm` beat the distributional plans on 2023 are no longer clear.
- **Monte Carlo matters more than the copula:** `dist_copula` vs `dist_independent`
  pre-positioned: -0.4% to +0.7%, no clear difference in 30/30 (the 2023 "clear" edge is gone,
  consistent with noise). But the noise-free `dist_exact` is clearly better than both sampled
  versions in 17-18/30 (-2.6% to -4.7%), clearly better than `point_median` in 24/30 (-5% to
  -18%), and 5.1% better than `point_lgbm` on average (-0.9% to -8.6%; not a declared
  comparison). 1,000 scenarios leave enough sampling error in each county's average to cost 3-4%
  regret.
- **Recourse:** -45% to -62% vs every point policy, **robust 30/30 both years**. Distributional
  planners hold 88-94% in reserve. vs `wait_and_see`: `dist_copula` clearly better in **15/30**
  (as on 2023), `dist_independent` in 12/30, never worse; -0.3% to -8.9%; clear at budget shares
  >= 1 (`cox_ph`) / >= 2 (`lgbm_log`), about 0 when crews are scarce. Same pattern as 2023.
- **Copula with recourse:** vs independence -0.0% to -2.1%, clear in **10/30** (7/30 on 2023),
  never clearly worse in the main run. A small but consistent direction in both years; not
  robust. Sensitivity runs: clear in 3/5 (delta 0.25), 2/5 (delta 0.75), 0/5 fixed budgets.
- **By storm size** (e = 0.6, share 1): pre-positioned, the distributional plans now beat both
  point policies on storms with 51+ counties (58.9% vs 62.2% / 60.3%; reversed from 2023) and
  lose to `point_lgbm` on 2-10 counties (29.1% vs 23.0%; `dist_exact` 24.4%: sampling noise
  hurts most on small storms). Recourse: 17.6-21.5% in every group.
- **Sensitivity runs** (e = 0.6, `cox_ph`): same directions. delta 0.25: recourse vs
  `point_lgbm` -13% to -23% (clear 4/5), vs `wait_and_see` -4.5% to -24% (clear 5/5): when
  waiting is costly the forecast earns more. delta 0.75: -77% to -81% vs point, -0.0% to -1.9%
  vs waiting. Observed hours as truth, fixed budgets, own-crew multipliers: no verdict against
  the distributional plans.

**The numbers to report (2024, e = 0.6, budget share 1, `cox_ph`):** population 57.6%,
`point_lgbm` 38.6%, `point_median` 41.1%, `dist_copula` pre-positioned 38.1% (`dist_exact`
36.8%), `wait_and_see` 19.1%, `dist_copula` with recourse **18.3%**.

**Plain-language reading (for the report / team):** on both years, placing crews by a forecast
beats placing them by county size by about a third. If every crew must be placed before the
storm, the uncertainty-aware plan is about as good as the best single-number forecast
(LightGBM) and clearly better than its own median when crews are scarce; computing it without
sampling noise helps a few percent more. The large gain comes from using the uncertainty to
decide to wait: holding most crews back and sending them once the damage is known halves the
excess customer-hours, and the forecast adds up to ~9% on top of a no-forecast hold-back rule
when crews are plentiful. Modeling which counties are hit together helps slightly (1-2%) and
only with recourse. 2024 has now been looked at five times (Phases 2-6), each with frozen
settings.

---

## 2026-11-29 — Phase 6 decision layer: 2023 results (`evaluation/decision_val.py`, `make decision`)
229 storms of 2023 with 2+ counties (2,518 county rows). Models fitted on 2019-2022. Training
constants: own crews restore an outage of 2.83% of customers at the historical pace; 279
customers per crew (fixed-budget run only). Matrix as declared plus the two additions logged
above. Every recourse plan converged; smallest raw regret -1.5e-11 (rounding). Total regret, %
of the oracle's customer-hours, e = 0.6, `cox_ph` (lower = better):

| budget share | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|
| population | 37.4 | 51.0 | 65.9 | 81.4 | 94.5 |
| point_lgbm | 25.4 | 33.3 | 41.0 | 49.1 | 56.9 |
| point_median | 24.4 | 33.0 | 42.6 | 51.2 | 59.7 |
| dist_independent, pre-positioned | 25.8 | 34.1 | 43.6 | 53.8 | 63.6 |
| dist_copula, pre-positioned | 25.5 | 33.7 | 43.2 | 53.5 | 63.0 |
| dist_exact, pre-positioned | 25.6 | 33.8 | 43.2 | 53.6 | 63.5 |
| wait_and_see (no forecast) | 12.2 | 15.7 | 20.1 | 25.3 | 30.6 |
| dist_independent, recourse | 12.5 | 15.8 | 19.4 | 23.5 | 27.5 |
| dist_copula, recourse | 12.6 | 15.7 | 19.2 | 23.3 | 27.2 |

(Point and population policies never hold crews back, so their two modes are identical.)
Verdicts over the main run (30 settings: 3 elasticities x 5 budget shares x 2 restoration inputs):
- **A forecast beats population shares:** `point_lgbm` -25% to -42% regret vs `population`, clear
  in 27/30 (the 3 others: smallest budget with `lgbm_log`).
- **In the roadmap's pre-positioned mode, a range does not beat a number.** `dist_copula` vs
  `point_median`: no clear difference in 30/30 (-6.5% to +6.1%); vs `point_lgbm`: no clear
  difference in 26, **`point_lgbm` clearly better in 4** (the largest budgets with `cox_ph`;
  up to +13%). The distributional plans get relatively worse as crews get more plentiful. The
  roadmap's thesis ("the gap widens when crews are scarce") is not supported in this mode.
- **Copula, pre-positioned: as predicted, no real effect.** `dist_copula` is "clearly" better
  than `dist_independent` in 23/30 settings, but by 0.7-2.6%, and neither differs clearly from
  the noise-free limit `dist_exact` in any setting (exact vs copula -0.1% to +2.7%, vs
  independent -1.4% to +0.3%). Reading: Monte Carlo variance (correlated draws give correlated
  sampling errors that partly cancel in the allocation), which the storm bootstrap cannot see.
- **Recourse: the distributional planners hold 88-95% of the crews in reserve** and cut regret by
  44-59% vs every point policy, clear in 30/30 under both restoration inputs. **But most of that
  is the value of waiting:** `wait_and_see`, which uses no forecast, gets most of the way. The
  forecast adds a clear gain over waiting only when crews are plentiful: `dist_copula` vs
  `wait_and_see` +3% to +5% at share 0.25 (not clear), about 0 at 0.5, -4% at 1 (clear with
  `lgbm_log` only), -8% at 2 and -11% to -12% at 4 (clear everywhere): 15/30 clear, never worse.
  `dist_independent`: 12/30.
- **Copula, recourse: no robust value.** `dist_copula` vs `dist_independent` -2.3% to +0.6%,
  clear in 7/30 (budget share 2-4, mostly `lgbm_log`), never clearly worse in the main run; with
  fixed budgets, independence is clearly better at 20 crews (+1.7%).
- **By storm size** (e = 0.6, share 1): pre-positioned, the point policies beat the
  distributional ones on storms with 51+ counties (31.0% / 32.6% vs 36.1%); on 2-10 counties
  the distributional ones beat `point_lgbm` (24.0% vs 25.9%) but not `point_median` (21.2%). With recourse every storm-size
  group gains about equally (13-21%). Top decile of storms: same ordering as the total.
- **Sensitivity runs** (e = 0.6, `cox_ph`): observed restoration hours as truth: same verdicts,
  `point_lgbm` now clearly better than `dist_copula` pre-positioned in 2/5 budgets (+9%, +11%).
  delta = 0.25 (a late crew worth a quarter): planners still hold back, recourse vs point
  -12% to -18% (no longer clear), vs `wait_and_see` -4% to -22% (clear in 2/5): when waiting
  is costly the forecast matters more. delta = 0.75: -79% vs point, no clear difference from
  `wait_and_see`. Fixed budgets 5-80 crews: same picture as small budget shares (the distributional
  recourse planners 0.1-6.1% worse than `wait_and_see`, not clear).
- **Found while reading the results:** damage is unchanged when own crews and the budget are
  scaled together (both are crews), so the own-crew sensitivity (lambda x 0.5, x 2) is exactly
  the main run at budget shares x 2 and / 2: it extends the budget range to 0.125-8 rather than
  testing a separate assumption. Its verdicts match that reading.

**Rehearsal of the 2024 script** (`make final-decision ARGS=--rehearse`, 2023 standing in):
reproduces the stored 2023 results exactly (largest relative gap 0, 0 of 1,320 verdicts differ).

**Plain-language reading (for the report / team):** placing crews by a forecast is much better
than placing them by county size. But if every crew must be placed before the storm, knowing
the forecast's uncertainty does not lead to better placements than a single number: on 2023 it
is no better, and slightly worse when crews are plentiful. What uncertainty buys is the
knowledge that you should wait: planners that see how wide the forecast is keep most crews back
and send them once the damage is known, which cuts the excess customer-hours by about half (with
a late crew worth half a placed one). A no-forecast "hold everything back" rule gets most of
that; the forecast adds up to 12% more when crews are plentiful. Modeling which counties get
hit together (the copula) changes the decisions very little in either mode.

---

## 2026-11-29 — Phase 6: two policies added after the first 2023 run (logged deviation)
**What happened, in order.** The first 2023 run of the pre-declared matrix (entry below,
unchanged) showed: (1) in pre-positioned mode `dist_copula` was "clearly" better than
`dist_independent` in 23 of 30 settings, by only 0.7-2.6%, although the objective cannot use
the dependence; (2) in recourse mode the distributional planners hold ~90-95% of the budget in
reserve and beat the point policies by 44-59% in all 30 settings.
**Added, with no other change to the matrix or settings:**
- **`wait_and_see` (recourse only):** every crew held back and sent once the peaks are known,
  no forecast used. (2) could mostly be the value of waiting, not of the forecast; without this
  rule the recourse comparison has no forecast-free reference. It should have been declared.
- **`dist_exact` (pre-positioned only):** each county's exact average under the Phase 3
  marginal (quadrature over 4,000 percentiles, no sampling): the limit both `dist_*` policies
  reach with infinitely many scenarios. Suspected cause of (1): with the copula, the 1,000
  draws of neighbouring counties are correlated, so their sampling errors are correlated too and
  partly cancel in the allocation (which depends only on the counties' relative averages). That
  is Monte Carlo variance, which the storm bootstrap cannot see (it treats each storm's result
  as fixed), not value from the dependence.
- New comparisons: `dist_exact` vs each `dist_*` and vs `point_median` (pre-positioned);
  each `dist_*` vs `wait_and_see` (recourse).
Both additions can only make the headline claims harder (a forecast-free rule and a noise-free
version of the policy); neither changes a declared policy, setting or metric. The 2024 test runs
the extended matrix.

---

## 2026-11-29 — Phase 6 decision layer: choices fixed before any regret is computed (`config/decision.yaml`)
Set before the decision layer is run on any storm. Nothing below is chosen on 2023: 2023 is the
first look (and the place to find bugs), 2024 is run once at the end with these settings frozen.
Any change made after the 2023 results are seen is logged here as a deviation.

**Why the roadmap's design was changed (two findings, before any run):**
1. **Under the roadmap's objective the copula cannot change a decision.** Each county's damage
   depends only on its own outage and its own crews, and the planner minimizes the *average*
   over scenarios. The average of a sum is the sum of each county's average, so the best
   allocation depends only on each county's own forecast distribution, never on which counties
   are hit together. `dist_copula` and `dist_independent` would place the same crews (up to
   Monte Carlo noise), and the required ablation would be null by construction, not by evidence.
   Joint hits can only matter if a decision is made **after** some of the outcome is seen, i.e.
   with recourse. So the roadmap version is kept as the headline (does a *range* beat a
   *number*?) and a recourse mode is added where the copula gets a fair test.
2. **Fixed crew counts and the zero-crew floor.** Storms cover 2 to 138 counties, so 5 or 80
   crews mean very different scarcity in different storms; and with `min_crews = 0.1` a county
   with no crews is 10^e times slower than one with a single crew, which makes the damage
   non-convex once the budget is large and lets the floor drive the result.
   `customers_per_crew` turned out to be a pure scale factor (it multiplies every county's
   damage by the same constant), so it cannot set scarcity.

**Damage (customer-hours), one county, one scenario.** O = peak fraction x customers; h = the
Phase 5 model's mean restoration hours given that peak (`cox_ph`, fixed earlier; sensitivity
`lgbm_log`); r = O / customers_per_crew crews needed to restore in h hours (roadmap 10.1).
Crews at work = **L + x + delta z**: L the county's own crews (always there), x mutual-aid crews
placed before the storm, z reserve crews sent after the peaks are known (recourse mode only).
hours = h (r / crews)^e, damage = O x hours. Changes from the roadmap:
- **Own crews L replace `min_crews`.** L is enough to restore an outage of lambda x the county's
  customers at the historical pace; lambda = median peak fraction of the 2019-2022 restoration
  labels (2.83%, a typical storm outage). Damage is then smooth and convex in the crews, so the
  optimum is exact (below). Sensitivity: lambda x 0.5 and x 2.
- **Crews are continuous** (crew-equivalents), not integers: with budgets scaled to the storm
  they run from fractions to thousands, and the convex problem then has an exact solution.
- **Budget scaled to the storm:** a share rho in {0.25, 0.5, 1, 2, 4} of the crews the storm
  needs at the Phase 3 forecast median, the same budget for every policy. Fixed counts
  {5, 10, 20, 40, 80} as a secondary run, with customers_per_crew set so the median 2019-2022
  storm (2+ counties) needs 20 crews for its actual outage (279 customers per crew).
- Elasticity e in {0.4, 0.6, 0.8} (roadmap 10.2: assumed, swept, said so in the report).

**Optimizer (the same for every policy and the oracle).** Pre-positioned mode: minimize the
average damage over the policy's scenarios subject to sum x = budget. The objective is
sum_c a_c (L_c + x_c)^-e with a_c the scenario average of O h r^e, so the optimum is exact
"water-filling": L_c + x_c = t a_c^(1/(1+e)) wherever x_c > 0, t set by the budget. This
replaces the roadmap's greedy + local search (an approximation of the same optimum).
Recourse mode: choose x and a reserve K = budget - sum x; in each scenario the reserve is sent
where it helps most once the peaks are known (water-filling again, each reserve crew worth
delta = 0.5 of a crew placed in advance; sensitivity 0.25, 0.75). The planner minimizes the
average over scenarios of that second-stage damage. This is convex in x; solved with SLSQP and
exact gradients, started from the pre-positioned optimum and never accepted if worse.
A one-scenario forecast (point, population) never holds crews back (a late crew is worth less
and it thinks it knows where they're needed): only a forecast that carries uncertainty can
value a reserve, and only a joint forecast knows how often counties are hit at the same time.

**Policies (scenarios fed to the optimizer):** `population` (every county a typical outage,
lambda x customers) · `point_lgbm` (Phase 2 LightGBM `lgbm_full_raw`, the conditional mean) ·
`point_median` (the declared Phase 3 forecast's median: same model, uncertainty removed) ·
`dist_independent` (1,000 scenarios from the Phase 3 marginals, Sigma = I: the copula ablation) ·
`dist_copula` (the same draws through the Phase 4 `exp_decay` copula). Restoration hours for
every scenario from the same Phase 5 model (interpolated on a 41-point log grid of peaks
1%-100%, per county-storm row).
**Oracle (roadmap 10.4):** the same optimizer fed the single true outcome. **Truth:** the actual
peaks, with hours from the restoration model given the actual peak (primary: the experiment is
about the outage forecast, restoration is deterministic by design) or the observed hours where
an uncensored label exists (sensitivity). 2023 runs use models fitted on 2019-2022
(`train_*.pkl`, `fit_train_random.npz`), 2024 runs the refits on 2019-2023 (`final_*`).

**Metrics.** Regret per storm = damage(policy, truth) - damage(oracle, truth), >= 0 by
construction (the policy's crews are a feasible choice for the oracle). **Primary: total regret
as % of the oracle's total customer-hours** over the block's storms with 2+ counties. Also: the
storm-average of regret % of oracle (every storm counts once); both by storm size (2-10, 11-50,
51+ counties), storm type and the top decile of storms by actual customers out.
**Comparisons** (model minus reference): point_lgbm vs population, point_median vs point_lgbm,
dist_independent vs point_median, dist_copula vs point_median, dist_copula vs point_lgbm,
dist_copula vs dist_independent; in recourse mode also each policy with vs without recourse.
Paired storm bootstrap (2,000, 95%) on the primary; paired Wilcoxon signed-rank on per-storm
regret % (roadmap 11.2).

**What counts as a robust conclusion:** the same clear direction at every elasticity and budget
share, under both restoration inputs (`cox_ph`, `lgbm_log`; fixed 2026-11-29). A direction that
holds only for some settings is reported with the settings. Sensitivity runs (lambda,
observed-hours truth, fixed budgets, delta) are at e = 0.6 with `cox_ph`.
**Expected before running (said now so it can't be read in later):** in pre-positioned mode
`dist_copula` and `dist_independent` should differ only by Monte Carlo noise; that is a
property of the objective, not a finding about the copula.

---

## 2026-11-29 — Phase 5 2024 results (official run, `restoration_final_summary_test.parquet`)
Run once on Chandan's Mac (`make final-restoration`), after the rehearsal reproduced 2023
exactly (57/57 verdicts, largest gap 0) and after the Phase 6 restoration input was fixed
(entry below, pushed before the run). Refitted on 2019-2023 (5,528 labels) with the frozen
2023 settings; scored on 2024: 1,184 labels in 186 storms, 1,155 uncensored, 29 censored at
the next storm.

| model | MAE h 2023 | MAE h 2024 | C-index 2024 | customer-hours bias of the mean, 2024 |
|---|---|---|---|---|
| KM median, all | 8.13 | 9.55 | 0.500 | -46% |
| KM median by size | 7.45 | 8.66 | 0.617 | -18% |
| Weibull AFT | 7.13 | 8.42 | 0.658 | -20% |
| **Cox PH (chosen)** | **6.97** | **8.26** | **0.658** | **-20%** |
| LightGBM log hours | 7.10 | 8.45 | 0.668 | +1% |
| LightGBM hazard | 6.99 | 8.25 | 0.666 | -26% |

- **The numbers to report:** Cox restoration-time MAE **8.26 h** (2024), C-index **0.658**; vs the
  overall median **-13.5%** (clear), customer-weighted **-26%** (clear), vs Weibull -1.9%
  (clear). 2024 restorations ran longer than 2023 (median 6.25h vs 5.5h, mean 11.9h vs 10.3h), so
  every model's MAE rose.
- **57 verdicts: 43 same, 14 changed, 0 reversed.** The 2023 choice would stand on 2024:
  nothing more complex clearly beats Cox. **But Cox's gain over the size table is no longer
  clear** (-4.5% MAE, -6.4% customer-weighted, both intervals across 0), nor is any other
  model's. Honest reading: conditioning on the peak's size gets most of the way; the covariates
  add a little that is clear on 2023 only.
- New on 2024: the hazard model clearly beats LightGBM log hours (-2.4% MAE); neither differs
  clearly from Cox.
- **Post-storm weather:** the tree gains seen on 2023 mostly fade (only LightGBM log's top-peak
  MAE, -3.0%, stays clear); it still hurts Cox's customer-weighted MAE (+2.4%, clear). The
  "crews are slower in ongoing weather" effect is weak in these data.
- **With the Phase 3 forecast median as the peak:** Cox 9.29h (+12%), again close to the overall
  median: the peak carries most of the skill.
- **The mean's undercount holds on 2024** and confirms the pre-declared Phase 6 sensitivity:
  Cox -20% in total customer-hours (by size: -6%, -8%, -9% below 10% of customers; -25% at
  10-25%; -35% above 25%), LightGBM log +1% overall (+2% to +10% by size, -14% above 25%).
- Final models (refitted on 2019-2023) for Phase 6: `models/restoration/final_<model>.pkl`
  (git-ignored, on the Mac). 2024 has now been looked at four times (Phases 2-5), each with
  frozen settings.

---

## 2026-11-29 — Phase 6 restoration input fixed before the 2024 restoration test (`config/decision.yaml`)
Set after the 2023 scoring and **before** `make final-restoration` opens 2024.
- **Primary:** the declared Phase 5 model, `cox_ph`. Phase 6's damage function adds up
  customers x hours, so each county's base restoration time is the model's **mean** (restricted to
  168h) given that scenario's peak, not the median. The median is what the Phase 5 MAE scores;
  the mean is what an expected customer-hours objective needs.
- **Pre-declared sensitivity:** on 2023, Cox's mean undercounts customer-hours (-27% overall,
  -40% above 25% of customers out), while `lgbm_log` with its smearing factor is within +2%.
  The headline Phase 6 results (regret by policy, regret vs crew count, at every elasticity) are
  rerun with `lgbm_log`'s mean in place of Cox's. A conclusion is reported as robust only if it
  holds under both; if they disagree, both are reported.
- Why not switch the Phase 5 model: it was chosen on 2023 MAE under a rule fixed in advance;
  choosing again on a metric looked at afterwards would be tuning on 2023. Both restoration
  inputs give every policy and the oracle the same hours, so the comparison between policies
  stays controlled (roadmap 10.6) in each run.
- The 2024 test reports MAE, C-index and the mean's bias for every candidate, so both inputs
  have a 2024 check before Phase 6 uses them.

---

## 2026-11-28 — Phase 5 restoration: 2023 scores and choice: `cox_ph` (`evaluation/restoration_val.py`)
Fitted on 2019-2022 (4,584 labels, 61 censored: 60 at the next storm, 1 at 168h), scored on
2023 (944 labels in 176 storms; 930 uncensored, 14 censored at the next storm). All post-storm
weather windows had their full 18 hours.

| model (2023) | MAE h | MAE top-decile peaks | customer-weighted MAE | C-index |
|---|---|---|---|---|
| KM median, all | 8.13 | 21.7 | 16.1 | 0.500 |
| KM median by size | 7.45 | 16.1 | 12.7 | 0.595 |
| Weibull AFT (pen. 0.1) | 7.13 | 17.0 | 12.3 | 0.653 |
| **Cox PH (pen. 0.1), chosen** | **6.97** | **16.0** | **11.6** | **0.652** |
| LightGBM log hours | 7.10 | 16.8 | 12.0 | 0.666 |
| LightGBM hazard | 6.99 | 16.0 | 11.5 | 0.658 |

- **Tie rule:** Cox is clearly better than the overall median (-14.3%), the size medians (-6.5%)
  and Weibull (-2.2%); neither LightGBM model is clearly better than Cox (log hours +1.9%,
  hazard +0.2%, both intervals across 0). So the trees add nothing a proportional-hazards model
  doesn't already get, at this sample size. Customer-weighted MAE: Cox -28% vs the overall
  median, -8.7% vs the size medians (clear).
- **By outage size:** every model gains most on mid-size outages (5-25% of customers). On the
  26 labels above 25% (6 storms) the size median is best (19.5h vs Cox 21.6h): too few big
  outages for the covariates to help there.
- **The peak carries most of the skill.** With the Phase 3 forecast median in place of the true
  peak, Cox's MAE rises to 7.91h (+13%), close to the overall median (8.13h). In Phase 6 the
  peak comes from each scenario, so the restoration varies with it.
- **Post-storm weather (ablation, roadmap "crews are slower in ongoing weather"):** it helps the
  trees (LightGBM log -1.4%, hazard -1.6% MAE, both clear) but not the linear models (Cox +1.2%
  not clear, Weibull +1.0% clear; Cox customer-weighted +3.3% clear). The effect exists but is
  non-linear; as declared, the chosen model keeps the group.
- **The mean for Phase 6 is too short on big outages.** Total customer-hours from Cox's mean
  fall 27% short of the actual (peak x hours); by size: -4% to -10% below 10% of customers, -25%
  at 10-25%, -40% above 25% (mean 23h predicted vs 39h actual). The size medians, Weibull and the hazard
  model show it too (-25% to -31%; the overall median -48%); LightGBM log hours with its smearing factor (2.15) is within +2%. A model
  chosen on MAE (medians) is not the one whose mean is right in the tail. Not re-chosen on this
  (it would be choosing on 2023 after seeing it); flagged for Phase 6 (see the handover).
- Tuning (own loss on 2023): penalizer 0.1 for both lifelines models (log-likelihood within 0.02%
  of 0.01); LightGBM log 31 leaves / 100 min child / 163 rounds; hazard 15 / 100 / 225 rounds.

---

## 2026-11-28 — Phase 5 restoration: choices fixed before fitting (`config/models/restoration.yaml`)
Set before any restoration model is fitted or any 2023 score is seen.
- **What is predicted:** hours from a county's peak to the first slot <= 5% of the peak (Phase 1
  label), **given the peak**. The model is scored with the true peak; Phase 6 passes scenario
  peaks. A check with the Phase 3 forecast median in place of the true peak is reported, not
  used for the choice. Deterministic by design (roadmap 9.3).
- **Labels:** the 6,715 `restoration_usable` rows. Phase 1 censors only at 168h or the end of
  the data (3 labels). **Added here, in the Phase 5 module (Phase 1 columns unchanged):** a
  label is also censored at the next storm's window start in that county (112 labels run past
  it, 106 of them on truncated rows: their duration includes the next storm's damage; 62 in
  2019-2022, i.e. 1.4% of the training labels, median follow-up 15h) and at the start of the
  next split block. A label censored before 0.25h is dropped.
  Alternative considered: keeping Phase 1's durations (simpler, but mixes two storms).
- **Inputs:** Phase 2 `full` set (35) + `peak_log_frac` + `post_*` weather in (last event + 6h,
  last event + 24h] (the hours right after the `fc_*` window; the cached weather reaches last
  event + 24h; same perfect-forecast assumption as `fc_*`) + `hist_rest_*` (count and median
  hours of this county's restorations that had ended before issue time, last 3 years). Never
  inputs: peak time, sustained / spiky peaks, customer-hours (outcomes Phase 6 doesn't have).
  Ablation: the chosen model without `post_*` (does weather after the storm slow restoration?).
- **Candidates, in order of simplicity:** Kaplan-Meier median of all labels -> KM median by
  outage size (bins 1-2-5-10-25-100%) -> Weibull AFT -> Cox PH (both lifelines, standardized
  inputs, training medians fill NaN plus missing flags, L2 penalty from {0.01, 0.1, 1}) ->
  LightGBM L2 on log hours, censored labels dropped (roadmap step 1) -> LightGBM discrete-time
  hazard over 17 time bins (0.25h ... 168h; censoring handled exactly). LightGBM uses the Phase 2
  point model's parameters and grid. Each candidate is tuned on its own loss on 2023 (lifelines
  penalty: log-likelihood; LightGBM early stopping and grid: L2 on log hours / hazard log loss),
  as in Phase 2; only the choice between candidates uses MAE. The list does not grow after
  2023 is seen.
- **Choice on 2023: MAE (hours) of the predicted median** on uncensored labels (the roadmap
  metric; the median is what minimizes it). Tie rule as in Phases 2-4: the simplest model that
  no more complex one beats clearly (paired storm bootstrap, 2,000 resamples, 95%). Also
  reported: Harrell's C-index (censoring-aware), MAE by size bin and on the top decile of peaks,
  customer-weighted MAE, MAE without spiky peaks (11% of labels, median 0.5h).
- **Median and mean:** MAE rewards the median, but Phase 6's damage (customers x hours) needs the
  **mean**, about twice the median here (training: median 5.5h, mean ~10h). The chosen model
  delivers both (survival models from their curve, restricted to 168h; `lgbm_log` by a smearing
  factor from leave-one-training-year-out residuals); the bias of the mean in total customer-hours is reported.
- **Disclosure:** the first look at the labels (before these choices) printed a per-year summary
  of restoration hours for all years, 2023 and 2024 included (counts, mean, quantiles), and the
  share of labels past the next storm for all years. No model was fitted; the bins and choices
  above were checked against 2019-2022 only.

---

## 2026-11-28 — Phase 4 2024 results (official run, `copula_final_summary_test.parquet`)
237 storms of 2024 with 2+ counties (35,574 county pairs). Refit on 2019-2023: decay
0.46 exp(-d / 115 km), the same as on 2019-2022 (0.46, 116 km); leave-one-year-out gains per
storm: one shared correlation 0.69, decay 1.06, decay with floor 1.06, size floor 1.07.
**The numbers to report (chosen `exp_decay` vs independence, paired storm bootstrap):**

| score | 2023 | 2024 |
|---|---|---|
| variogram (choice metric) | -6.8% clear | **-2.8% clear** |
| energy | -2.2% clear | **-0.7% clear** |
| regional-total CRPS | -5.5% clear | **-4.5% clear** |
| variogram, top decile of storms | +2.0% worse, clear | +3.5% worse, clear |
| energy, top decile | +0.9% worse, clear | +1.1% worse, clear |
| regional total, top decile | -2.2% not clear | -1.7% not clear |

- **The exit claim holds on 2024:** the copula's scenarios beat independence on every
  whole-storm score; the regional-total gain barely shrinks (-5.5% -> -4.5%), the pattern gain
  (variogram) shrinks by more than half. On the largest storms the copula is still worse than
  independence on the pattern scores, both years.
- **Verdicts 2023 -> 2024:** 90 compared, 59 same, 31 changed, **0 reversed**. Of the 31, 29 go
  from clear to not clear (small structure-vs-structure differences, and one shared correlation
  vs independence on the energy score, -1.6% -> -0.5%). Two go from not clear to clear: decay
  with floor beats plain decay on the regional total (-0.14%, negligible), and **on the largest
  storms' regional total, one shared correlation beats decay** (decay +1.4% vs it): the
  storm-wide surprise of big storms again.
- **The 2023 choice would stand on 2024:** decay beats one shared correlation clearly (-0.7%),
  neither floor beats decay; the tie rule gives `exp_decay` again.
- **Marginals unchanged:** county CRPS from scenarios within 0.22-0.23% of the quantile CRPS.
- **Tail co-occurrence, 2024:** both counties above their own 90% quantile in 5.4% of pairs
  observed (2023: 4.3%), copula 1.6%, independence 1.0%. Better than independence, far from the
  observed rate; in 2024 the gap is large at every distance up to 300 km (5-6.5% observed vs
  1.2-2.3%) and in storms of 21+ counties (6.2-6.7% vs 1.4-1.6%). Phase 3 already saw 2024's
  bigger outages leave the corrected forecasts short in the upper tail (q95 92.8%); the joint
  version of that shortfall is bigger, and a copula with fixed marginals cannot remove it.
- **Report line:** *joining the county forecasts with a distance-decay Gaussian copula improves
  whole-storm forecasts over treating counties as independent (regional total -4.5%, clear on
  2024), but on the largest storms it does not, and joint extremes stay under-predicted because
  the forecasts themselves under-call big storms.* Whether the copula pays off in crew
  allocation is Phase 6's question (the independence ablation, `Sigma = I`, is kept for it).

## 2026-11-28 — Phase 4 one-time 2024 test (`evaluation/final_test_copula.py`, `make final-copula`)
Same protocol as the Phase 2 and 3 tests, decided before 2024 is looked at, run once.
- **Frozen from 2023:** the chosen structure (`exp_decay`, from `copula_choice_val.parquet`), the
  PIT rule (random, 20 draws), the scenarios (1,000, seed 535), the scores and the tie rule. Every
  frozen file's config hash must match.
- **Refitted on 2019-2023:** every structure's parameters (and the blend's kappa, leave-one-year-
  out over five years). Percentiles for 2019-2022 come from the out-of-fold training forecasts as
  before; for 2023 from the 2023 validation forecasts (trained on 2019-2022, so also
  out-of-sample). The Phase 3 test refit computed 2019-2023 out-of-fold forecasts internally but
  did not store them; recomputing them (5 seeds x 5 folds of LightGBM) would change nothing about
  which outcomes are out-of-sample, so the stored ones are used.
- **2024 forecasts:** `lgbmq_full_log_qavg_cp` from `quantile_predictions_test.parquet`
  (Phase 3 test), unchanged; its config hash is checked with the Phase 3 test recipe.
- **Scored like 2023:** every structure on the 2024 storms with 2+ counties; each comparison
  bootstrapped over the 2024 storms and set next to its 2023 verdict (changed / reversed).
- **Rehearsal:** `--rehearse` runs the whole pipeline with 2023 standing in for the test year and
  writes nothing. It was run in the development workspace before the official run and reproduced
  the 2023 results exactly (90 of 90 verdicts). No 2024 outcome or score was computed or looked
  at in the workspace (the 2024 forecast file was opened once, to list its columns); nothing was
  changed after the rehearsal.
- The refitted matrices go to `models/copula/fit_final_random.npz` for Phase 6.
- 2024 is now looked at for the **third** time in total (Phase 2 point models, Phase 3
  distributions, Phase 4 copula), each with frozen settings.

## 2026-11-28 — Phase 4 step 5: figures and spatial clustering (`viz/copula.py`)
`make copula` -> `results/figures/copula/`: `copula_scenarios_<storm>.png` (3 largest 2023
storms), `copula_dependence.png`; `results/metrics/copula_moran_val.parquet`.
- **Scenario maps:** actual peak and forecast median next to three copula and three independent
  scenarios. Column k of both rows uses the same normal draws (scenario k of 1,000, the first
  three, not picked), so the only difference is the correlation. Same fixed bins as every map.
  By eye, the difference between single copula and independent scenarios is subtle; it shows in
  the spread of the regional total, printed on the figure (e.g. storm 20230907_03, 82 counties:
  10-90% range 46k-186k customers with the copula vs 77k-147k independent; actual 251k, above
  both: the big-storm under-call).
- **"Looks like a storm", as a number:** Moran's I of the forecast surprises (normal scores)
  over adjacent counties, for the 72 storms of 2023 with 10+ counties, observed vs the mean over
  100 scenarios: median observed 0.05, copula 0.03, independence -0.06 (its expected value is
  -1/(n-1)). Observed clustering exceeds the copula scenarios' average in 50% of storms (as it
  should if the copula is right) and the independent average in 71%. Report line: *the copula
  reproduces how clustered the surprises are; independence does not.* Note the observed
  clustering is mild: much of the spatial pattern of outages is already in the forecasts.
- **Dependence figure:** (a) correlation of surprises vs distance on 2019-2022 with the fitted
  decay and the size-floor curves (10 and 138 counties); (b), (c) joint exceedance of the 90%
  quantile on 2023 by distance and by storm size: observed, copula, independence.
- Colors: categorical slots 1 and 2 (blue copula, orange independence, validated as a pair);
  observed in ink. Orange is below 3:1 contrast, so every line is directly labelled and
  independence is also dashed; the numbers are in the results tables.

## 2026-11-28 — Phase 4 copula steps 3-4: scenarios, 2023 scoring, choice: `exp_decay`
`evaluation/copula_val.py` (part of `make copula`) -> `copula_scores_val.parquet` (per storm and
structure), `copula_bootstrap_val.parquet`, `copula_tail_val.parquet`, `copula_choice_val.parquet`.
- **Scenarios:** 1,000 per storm. A storm's correlated normals are pushed through each county's
  corrected quantile function (piecewise linear, flat beyond 5% / 99%, as in `crps.py`). The
  standard normal draws are seeded by the storm id and are the same for every structure (common
  random numbers), so structures differ by their matrix only, not by Monte Carlo luck.
  Scenarios are regenerated on demand (deterministic), not stored: 1,000 draws for 2024 alone
  would be over 10 MB.
- **2023 forecasts:** the declared model's validation forecasts
  (`quantile_ensemble_predictions_val.parquet`); the structures fitted on 2019-2022. Scored: the
  229 storms with 2+ counties (one-county storms get the same forecast from every structure).
- **Marginals unchanged (check):** each county's CRPS from the scenarios is within 0.17-0.24%
  of its CRPS from the quantiles for every structure (the Monte Carlo error of 1,000 draws).
- **Results, each structure vs independence (paired storm bootstrap, 2,000 resamples):**

  | structure | variogram (choice) | energy | regional-total CRPS |
  |---|---|---|---|
  | one shared correlation | -5.0% | -1.6% | -5.2% |
  | **distance decay (chosen)** | **-6.8%** | **-2.2%** | **-5.5%** |
  | decay with floor (= blend, kappa = inf) | -6.8% | -2.1% | -5.7% |
  | decay with storm-size floor | -5.6% | -1.8% | -5.5% |

  All clear (every interval below 0). The tie rule: decay beats one shared correlation clearly
  (-1.9%); neither floor beats decay (both clearly *worse*, +0.04% and +1.2%). **Chosen:
  `exp_decay`, 0.46 exp(-d / 116 km)**, the same under the midpoint-PIT fit, so the PIT rule
  does not change the choice.
- **The largest storms (top decile by customers out, 23 storms):** the copula is clearly
  *worse* than independence on the variogram (+2.0%) and energy score (+0.9%); the regional
  total is better but not clearly (-2.2%). The gain is on the typical multi-county storm.
- **Tail co-occurrence** (both counties above their own 90% quantile, share of pairs): observed
  4.3%, independence 1.0%, chosen copula 1.6%. Better than independence, as the roadmap asks,
  but far from the observed rate. Closest at short range (< 50 km: 2.3-2.5% vs 2.7-4.1%).
  By storm size the gap is in the big storms: 51+ counties 7.9% observed vs 1.4%; storms with
  up to 20 counties 0.5-0.6% observed, *below* every model's 1.0-2.1%.
- Roadmap exit item "tail co-occurrence matches history better than independence": met in
  direction, not in size. Report it that way.

## 2026-11-28 — Phase 4 copula: storm-size floor added after the first 2023 scoring (not chosen)
**What happened, in order.** The first 2023 scoring (five pre-declared structures) chose
`exp_decay` but showed two warning signs: on the biggest storms the copula was worse than
independence, and joint exceedances were 4.3% observed vs 1.6% predicted. To see whether this was
2023 or the model, the same tail check was run on the **training** percentiles: 3.6% observed vs
1.5% predicted by the training fit, i.e. the gap is in the training data too.
**What the training data show** (2019-2022, out-of-fold, `copula_tail_train.parquet`):
- The marginals are miscalibrated by storm size: share of outcomes above the corrected 90%
  quantile is 5% in storms of up to 10 counties, 12% at 21-50, 18% at 51+ (25% at 51+ in 2023).
  The forecast under-calls big storms and over-calls small ones. Storm size is the number of
  counties in the storm's footprint, which comes from the NOAA reports, so it is not a model
  input (Phase 2 kept NOAA-derived columns out on purpose).
- Big storms share a storm-wide surprise: the variance of a storm's mean normal score is
  n_counties x 1.3-1.6 for storms of up to 10 counties and x 14 for 51+ (1 under independence).
**What was added:** one structure, `exp_decay_size_floor`: decay plus a storm-wide correlation
`size_max * n / (n + size_half)` for a storm of n counties (fitted: 0.57 n / (n + 288), i.e.
~0.02 at 10 counties, ~0.18 at 138). Chosen to address the second point using training data only;
leave-one-year-out on training it beats plain decay (1.120 vs 1.100 per storm, 3 of 4 years).
Scoring it uses the storm's county count, which the scenarios need anyway (they are drawn for
the storm's counties, and Phase 6 allocates crews among the same counties).
**Outcome on 2023:** clearly worse than plain decay (variogram +1.2%), so the unchanged tie rule
still picks `exp_decay`; nothing about the final choice was tuned toward 2023. On training it
lifts the implied joint exceedance in 51+ storms only from 1.3% to 1.8% (observed 4.6%).
**Why the copula cannot close the gap:** most of it comes from the marginal bias, not from
dependence. If 18% of each county's outcomes exceed the 90% quantile, independence alone gives
0.18^2 = 3.2% joint exceedances; a zero-mean copula can make counties move together but cannot
move a storm's forecasts up. The fix belongs in the marginals (e.g. conformal correction per
storm-size group, or a storm-extent feature), which would change the declared Phase 3 model.
Not done here; **future work and a known limitation for Phase 6**: crew totals in big storms
will be under-called whatever the copula.
**Alternatives considered:** keep the pre-declared list and report the gap (cleaner protocol,
but leaves an unexamined model problem); recalibrate the marginals by storm size now (changes
the declared Phase 3 model and uses a NOAA-derived quantity). The middle option was taken, and
it is logged here because it departs from "the list does not grow after 2023 is seen".

## 2026-11-28 — Phase 4 copula step 2: correlation structures fitted on 2019-2022
`make copula` -> `copula_params_train.parquet`, `copula_loyo_train.parquet`,
`copula_corr_distance_train.parquet`; matrices in `models/copula/fit_train_<tails>.npz`.
- **Distances:** great-circle between county centroids (`county_ref.parquet`).
- **Fitting:** exact Gaussian likelihood of each storm's normal scores (1,030 of the 1,039
  training storms hit 2+ counties), maximized over the structure's parameters (L-BFGS-B, two
  starting lengths, best kept), averaged over the 20 PIT draws. Reported as the gain over
  independence per storm. Each structure is also scored leave-one-training-year-out (fit on
  three years, score the fourth) as a training-side check; the choice is still made on 2023.
- **Blend:** base pre-declared as `exp_decay_floor` (it nests the other two structured models).
  The pair estimate is the uncentred correlation of the normal scores over the pair's shared
  storms (the scores are standard normal by construction). Result projected to the nearest
  correlation matrix (Higham 2002), eigenvalues floored at 1e-4, so every storm's sub-matrix has
  a Cholesky factor.
- **Results (random tails; gain over independence per storm, leave-one-year-out):**
  one shared correlation rho = 0.19: 0.73 · decay 0.46 exp(-d / 116 km): 1.10 ·
  decay with floor 0.05 + 0.43 exp(-d / 90 km): 1.10 · blend: kappa = inf, i.e. identical to the
  decay with floor. Decay beats one shared correlation in each of the four held-out years; the
  floor adds almost nothing (+0.001 per storm).
- **The pair-by-pair estimates only hurt out of year**, more so the more weight they get
  (gain at kappa = 160: 1.06; 40: 0.44; 20: -81; 5: -2,125 per storm). With a median of 13
  shared storms per pair they are noise; this is the evidence for the structured model.
- **Correlation of forecast surprises by distance** (pairs in the same storm): 0.31-0.34 within
  50 km, 0.26 at 75-100 km, 0.20 at 150-200 km, 0.15 at 200-400 km. Report line: *after the
  forecast, outages in neighbouring counties still move together, with a characteristic length of
  roughly 90-120 km.* Even adjacent counties correlate only ~0.45 at zero distance (sill < 1).
- **Observation, not acted on:** the correlation rises again beyond 400 km (0.22-0.25; 4% of
  pairs). Such pairs occur only in large multi-state storms, which suggests the storm-wide shared
  surprise is bigger in big storms. A storm-size-dependent floor is not one of the pre-declared
  structures and is not added after seeing data; future work.
- **Midpoint sensitivity:** decay lengths 3-5% longer (93 vs 90 km, 122 vs 116 km), parameters
  within 0.03; under the 10% line, so not flagged. Whether it changes the 2023 choice is checked
  in the scoring step.

## 2026-11-28 — Phase 4 copula: choices fixed before fitting (`config/models/copula.yaml`)
Set before any copula is fitted or any 2023 score is seen.
- **Marginal:** `lgbmq_full_log_qavg_cp`, the declared Phase 3 model. Not switched on the
  2024 results (the CNN scored slightly better there, not clearly). The CNN can be run through
  the same pipeline later as a sensitivity check only.
- **Percentiles (PIT) for fitting come from forecasts that did not see the storm:** the
  out-of-fold training quantiles (leave-one-year-out over 2019-2022), conformal-corrected on
  Phase 3's chosen scale (log), with **each year's shift fitted on the other three years**.
  The stored shifts (fitted on all four years pooled) would let each training outcome take part
  in its own correction; the leave-one-year-out version is the exact analogue of a new year at
  prediction time. The code checks that the stored shifts equal the pooled refit, so the two
  Phase 3 files belong together, and that both carry the current config hash.
- **Outcomes on a flat part of the forecast** (below the 5% quantile, above the 99%, or on a
  tie) only pin the percentile to an interval [lo, hi] (the forecast puts 5% / 1% of its mass at
  its outer quantiles). Default: a uniform draw in [lo, hi], exactly uniform PITs if the
  forecast is calibrated; the copula fit is repeated over 20 draws and averaged to remove the
  draw's noise. Sensitivity check: the midpoint; if it changes the chosen structure or moves the
  fitted decay length by more than 10%, that is reported. These rules affect only *fitting*:
  the 2023 / 2024 scores compare scenarios with the real outcomes directly.
  Alternatives considered: extending the tails (would change the declared Phase 3 forecast);
  writing the intervals into the likelihood as censored data (exact, but slow and complex for
  ~7% of rows; kept as a fallback if the sensitivity check shows the choice matters).
- **Correlation structures compared on 2023**, fixed now, in order of simplicity:
  independence (Sigma = I, the required ablation) -> one correlation shared by all counties of
  a storm -> exponential decay with distance -> decay with a floor -> blend of the pair-by-pair
  estimate with the structured one. The list does not grow after 2023 is seen. (One exception,
  made openly: a storm-size floor was added after the first 2023 scoring, see the entry
  "storm-size floor" above. It was not chosen.)
  Why structured first: a storm hits a median of 7 counties; the median county pair shares only
  13 training storms (10% share 5 or fewer, 28% share 20+), so a 150 x 150 pair-by-pair matrix
  is mostly noise and not positive definite. Ledoit-Wolf needs complete rows, which storms never
  give, so it is not used directly.
- **Choice metric on 2023: the variogram score** (p = 0.5, on `peak_frac`, averaged over the
  county pairs of each storm, then over storms), the proper score that reacts to which counties
  move together. The CRPS of the storm's regional total (customers out) is reported next to it as
  the easy-to-explain number; the energy score is reported but known to be weak at detecting
  wrong correlation. **Tie rule:** the simplest structure that no more complex one beats clearly
  (storm bootstrap, 95%) is chosen.
- Copula settings live in `config/models/copula.yaml`, not `evaluation.yaml`: the Phase 3 files'
  config hash covers `evaluation.yaml`, and editing it would force `make quantile` / `make cnn`
  reruns.
- **Check of the corrected out-of-fold forecasts** (`copula_pit_train.parquet`): pooled over
  2019-2022 the share below each level matches the level within 0.5 pp (mean gap 0.1 pp); by
  year the mean gap is 0.7-1.7 pp (55% of 2020's outcomes fall below the forecast median, 45%
  of 2019's). 5.6% of outcomes fall below the corrected 5% quantile and 1.0% above the 99%: these
  6.6% get the interval rule above; no ties inside. A year-level drift like this is shared by
  all counties of a storm, so part of the correlation the copula finds is "this year runs
  hotter / colder than forecast"; it is present at prediction time too, so it belongs in Sigma.

## 2026-11-27 — Phase 3 one-time 2024 test (`evaluation/final_test_dist.py`, `make final-dist`)
Same protocol as the Phase 2 test: decided before 2024 is looked at, run once.
- **Forecasts tested:** `lgbmq_full_log_qavg_cp` (carried forward), `cnn_full_log_qavg_cp`,
  `mlp_full_log_qavg_cp`, their uncorrected `_qavg` versions, and `climatology_dist`; point
  models from the Phase 2 test (CRPS = |error|). Comparisons in
  `evaluation.yaml: final_dist_comparisons`, also rerun on 2023 so each verdict has its
  validation counterpart.
- **Frozen from 2023:** LightGBM tree size (Phase 2) and per seed / level the boosting rounds
  early stopping found (new file `quantile_rounds_val.parquet`); CNN / MLP epochs per seed; the
  conformal scale of each model. Every frozen file's config hash must match the current config.
- **Refitted on 2019-2023:** the models (5 seeds each, no early stopping: rounds / epochs as
  frozen), the conformal shifts (now leave-one-year-out over the five years), and climatology.
- **Out-of-range check** extended to the ten weather-patch channels (centre cell).
- LightGBM and the CNN are fitted in separate subprocesses (the macOS OpenMP crash, above);
  the scoring process loads neither.
- Adding `final_dist_comparisons` changed the evaluation config, so `make quantile` and
  `make cnn` are rerun first (both deterministic) to restamp their files.
- Before the official run, the code was rehearsed end to end in the development workspace:
  the LightGBM part on the real 2024 rows, the CNN part on random stand-in patches (the real
  ones exist only on the run machine). Nothing was changed after the rehearsal; the reported
  numbers are those of the official run with the real patches.

## 2026-11-21 — Phase 3 step 6: CNN over ERA5 weather grids (`data/download_era5.py`, `features/grids.py`, `models/cnn.py`)
**Data source: ERA5 hourly single levels (Copernicus CDS), not Open-Meteo.** Open-Meteo's free
tier counts each grid point of a multi-location request as one call (10,000 a day), so 9x9
patches for every storm would take weeks. ERA5 is the reanalysis Open-Meteo itself serves for
history. Only the days a storm window touches are fetched: 1,520 days in
71 months, area 37.5-46.25N, 81.75-71.25W at 0.25 deg. Seven fields: 10 m gust (`fg10`; the CDS
long name is "10m wind gust since previous post-processing", not `i10fg`), u10, v10, total
precipitation, snowfall, 2 m temperature, mean sea-level pressure.
- **Request size: a year per request, not a month.** The CDS queue is the bottleneck, not the
  transfer: on 2026-11-21 one-month requests sat in the queue for hours (the CDS was reported at
  ~7,600 queued requests that month), so 71 monthly requests would have taken days. A request is
  a month x day grid, so a year request fetches each needed month for the union of needed days
  (~30% extra days; 7 requests in all) and the files are cut back into one set per month.
  Requests Copernicus rejects as too large are halved (months, then days, then variables).
- CDS queues at most 2 requests per user per dataset; a third is rejected ("Maximum number queued
  requests"). The downloader keeps two in flight and waits (up to 3 h) on that rejection instead
  of failing. Resumable through a manifest; a file that fails its checks stops the run instead of
  being retried.
- netCDF arrives as a zip of three files split by step type (instant / accumulated / max); each
  is checked for variables, grid and hours before it counts.

**Patches.** For each storm-county row: a 9x9 cell patch (2.25 deg) centred on the cell nearest
the county centroid, over exactly the tabular `fc_` window (issue time to last event + 6 h), plus
72 h before the issue time for antecedent precipitation. Ten channels: max gust, max sustained
wind (kt), total and max-1h precipitation, snowfall, freezing precipitation (precip minus snow
where 2 m temperature <= 0 C), min temperature, pressure drop, min pressure, 72 h prior
precipitation. A row missing any hour gets NaN and the CNN refuses to train on it.
- Checked against the tabular weather (Open-Meteo point series) on the 238 rows of the first
  two months, centre cell vs county feature: correlation 0.88 for gust (mean 34.6 vs 36.7 kt),
  0.81 wind, 0.95 total precip, 0.79 max 1 h precip, 0.99 min temperature and pressure drop,
  0.96 prior precip, 0.60 freezing precip (a threshold quantity; expected to agree least).

**Network** (roadmap 3.3): Conv(10->32, 3x3)-BN-ReLU-Conv(32->64, 3x3)-BN-ReLU-global average
pool, joined with the 35 tabular `full` features, MLP 128-64, 8 quantile outputs made
non-crossing by construction (base plus cumulative softplus steps). Pinball loss on
log(peak_frac + 1e-4), AdamW, early stopping on 2023 (patience 25), 5 seeds averaged, and the
Phase 3 conformal correction from leave-one-training-year-out predictions (each fold refitted
for the epochs its seed chose). Inputs standardized on training rows only; skewed non-negative
inputs log1p first; missing tabular values get the training median plus an indicator.
- **Control: `mlp_full_log`**, the same network without the patch. cnn vs mlp isolates what the
  grid adds; mlp vs LightGBM separates "neural network" from "weather grid".
- Comparisons (storm bootstrap) in `evaluation.yaml: cnn_comparisons`.
- **FIX: the first real run segfaulted on macOS** (`make: *** [cnn] Error 139`). The CNN process
  imported LightGBM and scikit-learn (through `models/quantile.py` and `evaluation/splits.py`),
  and on macOS each ships its own OpenMP runtime next to PyTorch's; on Linux all three share one,
  so the tests never saw it. Both are now imported only inside the functions that use them; a
  test checks that the CNN's imports load neither, and `cnn.main` refuses to start if they are.
  The test suite had the same problem once the CNN tests existed (pytest loads every test in
  one process): the PyTorch tests now live in `tests/torch/` and `make test` runs them in a
  second process; `tests/conftest.py` stops a run that has both libraries loaded.
Alternative considered: a larger patch or a pretrained backbone. Not with 12,707 training rows from
1,039 storms (rows of one storm share most of their patch).

## 2026-11-16 — Phase 3 step 5: `make` wiring
- `make train` → `scripts/train_all.py`: baselines → LightGBM point grid → **quantile step**
  (quantile models, 5-seed ensembles, conformal correction, CRPS and coverage bootstrap). The
  quantile step reads the point models' tree sizes and predictions, so it runs last. ~11 min
  in all; `make train ARGS=--quick` stops after Phase 2 (~1 min).
- `make quantile` runs the Phase 3 step alone (after a `make train ARGS=--quick`).
- The CRPS bootstrap stays inside the quantile step rather than moving to `make eval`: it needs
  the per-row losses of every forecast, which the step already holds; `make eval` keeps the
  Phase 2 point-metric bootstrap and robustness reruns.
- `make figures` now ends with the calibration plot; `make all` = train → eval → figures covers
  Phases 2 and 3.
- Fixed a test leak: `test_figure_steps` replaced every figure step with a recorder except the
  new calibration step, so `make test` was quietly re-drawing `calibration_val.png` from the real
  results. All steps are now recorded, and `test_train_steps` covers the quantile step and
  `--quick`.
- Checked: a full `make train` from the committed state reproduces every file in
  `results/metrics/`.
- `tests/test_phase1_data.py` now skips when the 15-minute grid is missing, not only when
  `panel.parquet` is: a clone with just the panel (no raw data) failed 4 grid tests instead of
  skipping them. Found while rebuilding the project from GitHub + the panel on 2026-11-19.

## 2026-11-16 — Phase 3 step 4: calibration plot (`viz/calibration.py`; roadmap exit item)
- **Figure:** `results/figures/calibration_val.png` (numbers in
  `results/metrics/calibration_curve_val.parquet`; in `make figures`). Left: reliability diagram
  (quantile level vs. share of 2023 storm-counties at or below that quantile). Right: the gap
  (share − level) in pp per level, with storm-bootstrap 95% intervals
  (`calibration.level_coverage_bootstrap`, 2000 resamples). The right panel is the one to read:
  gaps of 2–3 pp are invisible on a 0–1 axis.
- **Forecasts shown:** the model carried forward (`lgbmq_full_log_qavg_cp`), the uncorrected
  single model (`lgbmq_full_log`), county storm history (`climatology_dist`). Any ≤3 can be
  plotted with `--models`; `--split test` is ready for the one-time 2024 run.
- **Deviation, quantified** (mean |gap| over the 8 levels; per-level gaps in pp):

  | level | 5% | 10% | 25% | 50% | 75% | 90% | 95% | 99% | mean \|gap\| |
  |---|---|---|---|---|---|---|---|---|---|
  | uncorrected | +2.5 | +2.0 | +0.8 | −3.3 | −3.5 | −3.4 | −2.5 | −0.7 | 2.3 |
  | **5 seeds + conformal** | −0.2 | −0.9 | −1.3 | −0.5 | −0.3 | −0.6 | 0.0 | +0.3 | **0.5** |
  | county history | +2.4 | +1.4 | +0.7 | −0.7 | −0.9 | −1.0 | −1.0 | −1.2 | 1.2 |

  - Uncorrected: lower quantiles too high and upper ones too low, i.e. too narrow, and shifted
    low in the middle (the model under-calls intensity). Gaps clear of sampling noise at 5, 10,
    90 and 95%.
  - Corrected ensemble: no level's gap is distinguishable from zero; largest −1.3 pp (at 25%).
  - County history: too high at 5% (clear), otherwise within noise.
- **Per-level intervals are wide** (often ±3–4 pp around the middle levels): with 230 storms and
  outcomes shared within a storm, one level alone rarely settles calibration. The interval-
  coverage tests in step 2 (pooled over both tails) are the stronger evidence; the plot shows
  where the miscalibration is.
- Colors: categorical slots 1–3 of the reference palette, validated for all pairs (CVD ΔE ≥ 9.2);
  aqua is under 3:1 contrast on the surface, so every series also has its own marker and a
  direct label.

## 2026-11-09 — Phase 3 step 3: deep ensemble (`models/quantile.py`, `combine_seeds`)
- **What:** 5 seeds (535–539) of every quantile model. Each seed is a complete model: its own
  bagging and feature-fraction draws (LightGBM `random_state`), its own early stopping on 2023.
  The first seed alone stays `lgbmq_<set>_<kind>`, so every earlier result is unchanged.
- **Two ways to combine the seeds, both kept and compared:**
  - `_qavg` — average the seeds' quantiles level by level (Vincentization): one smoothed
    distribution; it hides disagreement between seeds rather than adding it.
  - `_mix` — the equal-weight mixture of the seeds' distributions: each seed's piecewise-linear
    quantile function at 200 evenly spaced levels, pooled, read back at the 8 levels. This is the
    version that adds seed disagreement as spread, as the roadmap intends.
  - Both are then conformally corrected (`_qavg_cp`, `_mix_cp`) from their own out-of-fold
    ensembles: every seed refitted leave-one-year-out and combined the same way.
- **2023 validation results** (CRPS, pp; storm bootstrap 95%):

  | model | CRPS | CRPS top decile | 80% covers | 90% covers | below q99 | 80% width | seed SD of median |
  |---|---|---|---|---|---|---|---|
  | full log, 1 seed, corrected | 1.458 | 8.82 | 80.2% | 91.3% | 99.4% | 4.27 | |
  | **full log, 5-seed average, corrected** | **1.456** | **8.80** | 80.5% | 90.6% | 99.3% | 4.31 | 0.058 |
  | full log, 5-seed mixture, corrected | 1.457 | 8.81 | 80.2% | 90.8% | 99.3% | 4.34 | 0.058 |
  | full raw, 1 seed, corrected | 1.470 | 8.86 | 80.4% | 91.4% | 99.2% | 4.27 | |
  | full raw, 5-seed average, corrected | 1.458 | 8.67 | 80.0% | 90.4% | 99.2% | 4.40 | 0.098 |
  | full raw, 5-seed mixture, corrected | 1.459 | 8.73 | 79.9% | 90.5% | 99.2% | 4.34 | 0.098 |

  - **Five seeds barely beat one.** Full log: CRPS −0.1% (not clear), top decile −0.3% (clear,
    tiny). Full raw: CRPS −0.8%, top decile −2.2% (both clear): the raw model was the noisier
    one, and with 5 seeds it catches up with full log.
  - **Mixture vs. average: no difference in CRPS** (0.0% / +0.1%, not clear); on the top decile
    the average is slightly better (by 0.2% log / 0.7% raw, clear).
  - **Why so little:** the seeds hardly disagree. The SD of the median across seeds is 0.06 pp
    (log) / 0.10 pp (raw), against an 80% interval ~3.7 pp wide, i.e. ~4–7% of the forecast's own
    spread (normal-equivalent SD = width / 2.56) and well under 1% of its variance. With 80% row
    and column subsampling as the only randomness, seeds are near-copies, so the mixture adds
    almost no spread (80% width before correction 3.64 → 3.72 pp) and the conformal step does
    the widening either way. **For the report:** seed ensembles are a weak estimate of epistemic
    uncertainty for boosted trees at this sample size; the outcome noise dominates. A bootstrap
    ensemble (each seed on a storm-resampled training set) would be the stronger test; not done.
  - All corrected ensembles stay calibrated (every headline coverage consistent with nominal in
    the storm bootstrap).
- **Choice carried forward: `lgbmq_full_log_qavg_cp`** (5-seed average, conformally corrected).
  Against the full raw ensemble it is a tie: CRPS +0.1% for raw (not clear), top decile −1.4%
  for raw (not clear). Log is kept for the best CRPS (1.456), the lowest calibration error of
  all full models (0.51 pp vs 0.70) and continuity with the Phase 2 best-MAE line. Against the
  single seed, the ensemble is a robustness choice (no dependence on one seed's luck), not a
  performance claim. Phase 4 (copula) reads its out-of-fold quantiles from
  `models/lgbm_quantile/oof_train.parquet`.
- **Cost:** the quantile step now refits 5 seeds × 8 levels × (1 + 4 folds) per model: 6 min
  on 2 cores here (it was ~75 s with one seed).
- **Files:** ensemble forecasts in `quantile_ensemble_predictions_val.parquet` (float32, 1.8 MB:
  near the 2 MB commit limit, so nothing more should be added to it); new summary columns
  `width_80` and `seed_spread` in `quantile_val.parquet`.

## 2026-11-09 — Phase 3 step 2: conformal recalibration (`evaluation/conformal.py`, `models/quantile.py`)
- **Why:** the quantile models are overconfident (80% interval → 74%), and the storm bootstrap
  says it is real (80% coverage of lgbmq full log: 74.6% [71.9, 77.0]; the interval excludes 80).
  It is **not a 2023 effect**: leave-one-year-out predictions on 2019–2022 are just as narrow
  (73–74% at 80%). Trees fit their quantiles to the storms they were trained on, so new storms
  land outside more often. A correction learned on the training years should therefore carry over.
- **Method: split-conformal, one level at a time.** Score = g(y) − g(q_τ); the shift for level τ
  is the ⌈τ(n+1)⌉-th smallest score; q'_τ = g⁻¹(g(q_τ) + shift), rows re-sorted. Correcting every
  level (not only one interval, as in CQR) fixes the whole distribution: CRPS, the 50/80/90%
  intervals and the one-sided 95/99% levels. Guarantee under exchangeability: P(y ≤ q'_τ) ≥ τ
  (and < τ + 1/(n+1) without ties). Tested on synthetic data (`tests/test_conformal.py`).
- **Calibration rows = out-of-fold predictions on the training years, leave-one-year-out**
  (4 folds; the storm issued 2018-12-31 joins 2019). Each fold refits every level with the frozen
  tree size and the round count its early-stopped model used, so no held-out data is needed and
  **2023 is never used to fit the shift**: 2023 stays an honest check of the correction.
  Years, not random storm folds: the narrowness to correct is the one seen on unseen years.
  Alternative considered: calibrating on half of the 2023 storms. Rejected: it halves the
  validation set (230 storms) and leaves the correction unchecked on the year it was fitted to.
- **Scale g:** raw (every county moves by the same fraction of customers) or log(y + 1e-4)
  (every county moves by the same factor). Chosen per model by leave-one-year-out CRPS on the
  training years, again without 2023: log for full log, both pre_storm models; raw for full raw
  (a near tie: 1.5165 vs 1.5168 pp). Shifts on lgbmq full log: q99 × 1.52, q95 × 1.31,
  q90 × 1.17, q5/q10 × 0.78.
- **Caveat:** on the training years themselves (out of fold) the correction leaves CRPS flat
  (full log 1.506 → 1.503; full raw 1.514 → 1.517). Its job is calibration; the CRPS change on
  2023 below is a small bonus, not a claim.
- **2023 validation results** (CRPS, pp; storm bootstrap 95%):

  | model | CRPS | CRPS top decile | 80% covers | 90% covers | below q95 | below q99 | cal. error |
  |---|---|---|---|---|---|---|---|
  | lgbmq full log | 1.471 | 9.32 | 74.6% | 85.2% | 92.5% | 98.3% | 2.33 |
  | **lgbmq full log, conformal** | **1.458** | **8.82** | **80.2%** | **91.3%** | **95.3%** | **99.4%** | 0.72 |
  | lgbmq full raw | 1.470 | 9.06 | 74.2% | 85.0% | 92.3% | 98.6% | 2.13 |
  | lgbmq full raw, conformal | 1.470 | 8.86 | 80.4% | 91.4% | 95.2% | 99.2% | 0.68 |
  | climatology_dist | 1.573 | 9.69 | 80.2% | 89.3% | 94.0% | 97.8% | 1.16 |

  - **Calibrated now:** every headline coverage of both corrected full models is consistent with
    its nominal level in the storm bootstrap (e.g. 80%: 80.2% [77.6, 82.6]); before, the 50/80/
    90/95% levels were all below nominal. Mean calibration error 2.3 → 0.7 pp.
  - **No CRPS cost:** conformal vs. uncorrected, CRPS −0.8% (log) / 0.0% (raw), not clear.
    **Top decile improves clearly:** −5.3% (log) / −2.1% (raw). The upper quantiles move up,
    which is where the model under-called intensity (Phase 2 handover §9).
  - **Exit test still passes:** full log conformal vs. the best point model: CRPS −21.6%, top
    decile −25.4% (both clear).
  - **New:** vs. county history, the corrected models now win on the largest outages too
    (top decile −8.9% log / −8.5% raw, clear; CRPS −7.3% / −6.6%, clear). Uncorrected, the top
    decile difference was not clear.
  - pre_storm models: same pattern (80% coverage 76% → 82%; CRPS unchanged).
- **Files:** `conformal_shifts_val.parquet` (shift per model / scale / level),
  `conformal_scale_choice_val.parquet`, `quantile_coverage_ci_val.parquet` (storm-bootstrap
  intervals for every headline coverage), corrected forecasts as `<model>_cp` in the existing
  quantile files. Out-of-fold training quantiles in `models/lgbm_quantile/oof_train.parquet`
  (git-ignored, 4 MB): Phase 4's copula needs PIT values from forecasts that did not see the
  storm, which in-sample quantiles would not give. `quantile_predictions_val.parquet` is now
  1.6 MB, under the 2 MB pre-commit limit; the deep ensemble reuses the same column names.
- Runtime: the quantile step goes from ~30 s to ~75 s (the out-of-fold refits).

## 2026-11-09 — Phase 3 step 1: CRPS, calibration, quantile LightGBM (`evaluation/crps.py`, `models/quantile.py`)
- **CRPS** = 2 × ∫ pinball_τ(y, Q(τ)) dτ, in the target's units (percentage points of county
  customers). A point forecast's CRPS is exactly its absolute error (`tests/test_crps.py`), so the
  Phase 2 point models enter comparisons with CRPS = MAE. The quantile function is piecewise
  linear between the forecast levels and flat beyond them (no invented tail mass), integrated on
  400 points. Checked against the normal distribution's closed form.
- **Calibration:** one-sided coverage at every level (share of y ≤ Q_τ, ideal τ) and central
  50/80/90% intervals. **Deviation:** 95/99% central intervals would need the 2.5%/0.5% quantiles,
  which the roadmap's level list lacks; the one-sided 95/99% coverage (the side crews care about)
  is reported instead.
- **Quantile LightGBM:** levels 5, 10, 25, 50, 75, 90, 95, 99%; full / pre_storm × raw / log.
  Tree size frozen from the Phase 2 point model of the same set and version (not re-tuned 8×);
  each level early-stops on 2023 with its own pinball loss. Crossing fixed by sorting each row
  (raw: 10% of rows crossed, log: 3%).
- **New baseline `climatology_dist`:** each county's training storm peaks as an empirical
  distribution (state pool below 5 storms). The roadmap only asks to beat the point model; a
  distribution that can't beat a county's own history isn't worth much.
- **Loss bootstrap:** `bootstrap_losses` = the same paired storm bootstrap on per-row losses
  (mean CRPS, and mean CRPS on the true top decile). The point-metric bootstrap was refactored to
  share the summary code; it reproduces the committed Phase 2 results exactly.
- **2023 validation results** (CRPS, pp; storm bootstrap 95%):

  | model | CRPS | CRPS top decile | 80% interval covers | below q99 |
  |---|---|---|---|---|
  | lgbmq full raw | **1.470** | **9.06** | 74.2% | 98.6% |
  | lgbmq full log | 1.471 | 9.32 | 74.6% | 98.3% |
  | lgbmq pre_storm log | 1.547 | 9.72 | 76.0% | 98.8% |
  | climatology_dist | 1.573 | 9.69 | 80.2% | 97.8% |
  | lgbm full log (point, CRPS = MAE) | 1.861 | | | |
  | climatology median (point) | 1.952 | | | |

  - **Roadmap exit criterion met on 2023:** lgbmq full log vs. the best point model (lgbm full
    log): CRPS −21% (clear), top decile −21% (clear).
  - vs. county history (`climatology_dist`): −6.5% (clear); top decile −4 to −6% (not clear).
  - full vs. pre_storm: −5% (clear); the forecast still carries the gain.
  - climatology as a distribution vs. as a number (median): −19% (clear). A range beats a
    number even with no model at all.
  - **Overconfident:** central intervals too narrow (80% → 74%, 90% → 85%; q95 → 92%), while
    climatology_dist is calibrated (80.2%). Next: conformal correction (roadmap 3.4).

## 2026-11-02 — Phase 2 one-time test on 2024 (`evaluation/final_test.py`)
- **Protocol (fixed before looking):** out-of-range check on every feature first (features only);
  then refit on 2019–2023 with the settings chosen on 2023 (num_leaves, min_child_samples and the
  early-stopped number of rounds, used unscaled; the config hash must match the tuning run);
  baselines refit on 2019–2023; score 2024 once; same storm bootstrap; verdicts next to 2023.
  The script refuses a second run without `--rerun`. Nothing was changed after seeing the scores.
- **Out-of-range check passed:** no feature within 10 pp of the stop line; largest shift
  `pre_snow_72h` (5.1% of 2024 rows outside the 2019–23 1st–99th range vs. 1.0% expected), a
  snowier pre-storm season, not an artifact.
- **2024 scores** (2,903 rows, 240 storms; percentage points of county customers):

  | model | MAE | RMSE | MAE top decile | bias |
  |---|---|---|---|---|
  | climatology mean | 2.923 | 6.095 | 14.137 | −0.654 |
  | climatology median | 2.604 | 6.582 | 16.313 | −2.223 |
  | persistence | 3.965 | 8.291 | 15.206 | −0.201 |
  | **lgbm full raw** | 2.676 | **5.653** | **12.652** | −0.583 |
  | **lgbm full log** | **2.460** | 6.363 | 15.613 | −2.136 |
  | lgbm pre_storm raw | 2.953 | 6.139 | 14.163 | −0.656 |
  | lgbm pre_storm log | 2.591 | 6.588 | 16.361 | −2.278 |

- **Verdicts (95% storm bootstrap), 2023 → 2024: 17 of 21 the same, 4 changed, 0 reversed.**
  - full raw vs. climatology mean: MAE −12.6% → −8.5%, RMSE −10.2% → −7.3% (clear both years);
    top decile −7.5% (not clear) → **−10.5% (clear)**.
  - full log vs. climatology median: MAE −4.7% → −5.5%, RMSE −4.7% → −3.3% (clear); top decile
    → −4.3% (clear on 2024).
  - full raw vs. persistence: better on all three on 2024 (MAE −32.5%).
  - full vs. pre_storm: better on all metrics on 2024 for both transforms.
  - pre_storm vs. climatology: no clear difference on any metric (raw MAE +1.0%).
- **Reading:** the 2023 gains shrink somewhat on 2024 (expected: 2023 was used for tuning), but
  every clear 2023 result holds, and on 2024 the full models also win on the largest outages.
  2024 is harder for every model (larger outages; all biases negative, i.e. under-prediction).
  The headline for the report is the 2024 number.
- Reproduce: `uv run python -m outage.evaluation.final_test` (after `make train` and `make eval`).

## 2026-11-02 — Phase 2 make targets (`scripts/`, Makefile)
- Thin wrappers, as in the roadmap's repository layout; every step also runs alone.
  - `make train` → `scripts/train_all.py`: baselines, then the LightGBM grid. Never touches 2024.
  - `make eval` → `scripts/run_experiment.py`: storm bootstrap, then robustness reruns
    (`ARGS=--quick` skips robustness). Phase 6 adds the crew-regret experiment here.
  - `make figures` → `scripts/make_figures.py`: SHAP, predicted-vs-actual maps, playback pages
    (Isaias + 3 largest 2023 storms), Isaias MP4 (`ARGS=--no-video` skips it).
  - `make all` = train → eval → figures, after `make data`.
- Timings (Linux workspace): train ~40 s, eval ~2 min (2 s with --quick), figures ~1.5 min.
- `tests/test_scripts.py` checks step order and flags with each step's main() replaced.

## 2026-11-02 — Phase 2 robustness checks (`evaluation/robustness.py`)
- Two variants (`config/evaluation.yaml`, `robustness:`), each rerunning baselines, the four tuned
  LightGBM models and the storm bootstrap, next to a rerun of the main setup:
  - **sustained_1h:** target `peak_sustained_1h_frac` (highest level held for a full hour), so
    one-slot feed glitches can't set the peak. Baselines are refit on the same target.
  - **no_spiky:** rows with `peak_spiky` removed from train and validation (1,212 of 12,707 train
    rows, 231 of 2,519 validation rows; all 230 validation storms remain).
- **Result: no conclusion reverses.** Of 21 comparison × metric verdicts, 17 are identical in all
  three runs and 4 are borderline (a clear result in some runs, "no clear difference" in others,
  always the same direction). Headline numbers, main / sustained_1h / no_spiky:
  - full raw vs. climatology mean: MAE −12.6 / −14.5 / −13.2%, RMSE −10.2 / −10.4 / −11.0% (all
    clear); top decile −7.5 / −8.4 / −8.3% (never clear).
  - full log vs. climatology median: MAE −4.7 / −4.0 / −4.0%, RMSE −4.7 / −4.3 / −3.7% (all clear).
  - full vs. pre_storm: better on MAE and RMSE in every run, for both transforms.
  - pre_storm raw vs. climatology mean: −1.7 / −3.0 / −3.3% MAE (borderline): the pre-storm model
    may be a few percent better than county averages, but it is at the edge of detectability.
- Report line: the conclusions don't depend on the peak definition or on spiky feeds.
- "Borderline" vs. "NO" is computed (`agreement()`): NO only when a clear result flips direction
  or contradicts another variant's point estimate.

## 2026-11-02 — FIX: `hist_missing_frac_365d` was a year marker; dropped (35 features)
- Found with the SHAP plot: the feature was the #3 driver of `lgbm_full_raw` and pushed **every**
  2023 row up (+0.58 pp on average, 100% of rows). Cause: its 365-day window for every 2023 storm
  includes the EAGLE-I gap Nov 13 – Dec 31 2022, so 2023 values are ~13.6% against ~0.6% in
  2019–22 and ~0.3% in 2024 (97% of 2023 rows and 40% of 2024 rows fall outside the training
  1st–99th percentile range). The only similar training rows are the 37 rows of the storm issued
  2018-12-31, which have no history at all, so the model extrapolated from one storm. No other
  feature shows this shift (checked all 35).
- Dropped, like `hist_days_available`: a coverage bookkeeping column, not information about the
  storm. `full` = 35 features, `pre_storm` = 23.
- Effect on 2023 (same pipeline, reproduced bit-for-bit on Linux and macOS):

  | model | MAE | RMSE | MAE top decile | bias |
  |---|---|---|---|---|
  | full raw, before → after | 2.430 → **2.146** | 4.573 → 4.594 | 8.850 → 9.573 | +0.386 → −0.212 |
  | full log, before → after | 1.876 → 1.861 | 5.175 → 5.091 | 11.977 → 11.831 | −1.589 → −1.572 |

  The raw model's earlier top-decile edge (−14.5% vs. climatology) was partly this artifact:
  a uniform push upward helps on the big outages the model under-predicts and hurts everywhere
  else. Now (bootstrap, 95%): full raw vs. climatology mean MAE −12.6%, RMSE −10.2% (both
  clear), top decile −7.5% (not clear); full log vs. climatology median MAE −4.7%, RMSE −4.7%
  (clear), top decile −4.0% (not clear); full beats pre_storm on MAE and RMSE for both; pre_storm
  is indistinguishable from climatology.
- Lesson for later phases: run the out-of-training-range check on every feature for the test
  year before the final run.

## 2026-11-02 — Phase 2 visualization (`src/outage/viz/`)
- **Color:** outage fraction uses one hue (blue, light → dark) in 8 fixed bins
  (0, 0.5, 1, 2, 5, 10, 20, 40, 100%), identical in every map and frame so storms and frames can
  be compared. Skewed bins because most storm-county peaks are < 1% and crews care about ≥ 5%.
  Missing values (grid status blank / feed down) are a hatched neutral texture, never a blue
  shade, so "no data" can't read as "no outage".
- **Playback** (`viz/animate.py`): window = issue time to last event + 120 h (targets.yaml),
  1-hour frames by default; bottom panel shows total customers out with the NOAA event period
  shaded. MP4 needs ffmpeg; without it a GIF is written (~9 MB for Isaias, so GIFs are
  git-ignored). Isaias check: Ocean NJ at 2020-08-04 19:00 = 216,332, the Phase 0 gate value.
- **Interactive playback** (`viz/playback.py` + `playback.html`): one self-contained HTML page
  per storm (~0.4 MB, no network needed), same data and bins as the MP4. Time slider, play /
  pause, scroll wheel steps time (1 h per notch, Shift = 15 min; a mouse notch is exactly one
  step, trackpad deltas accumulate), Ctrl/⌘ + scroll or pinch zooms, drag pans, county hover
  tooltip, click/drag on the total-customers chart to seek, table of the most affected counties
  at the current moment. Plain SVG + JavaScript rather than plotly: plotly's slider can't take
  the scroll wheel for time (it zooms the map) and inlining plotly.js would make each page ~4 MB.
  Outlines simplified to ~250 m. Checked in headless Chromium: no script errors, every control.
- The MP4 (`viz/animate.py`) stays for slides and the README.
- **Maps** (`viz/maps.py`): actual vs. predicted peak per storm, same bins; default the 12
  largest 2023 storms. Text under the panels: sum of county peaks (an upper bound on customers
  out at one time, since peaks need not coincide) and storm MAE next to the matching baseline.
- **Importance** (`viz/importance.py`): LightGBM's built-in TreeSHAP (`pred_contrib=True`), no
  new dependency; a test checks SHAP rows sum to the prediction. Top drivers of `lgbm_full_raw`
  after the fix: `fc_pressure_drop`, `fc_max_gust`, `county_log_customers`, `fc_min_temp`.
- County rings are re-oriented before drawing: matplotlib fills by the nonzero winding rule, so a
  hole wound the same way as its exterior would be filled (2 study counties have holes).

## 2026-11-02 — Significance and the NOAA-column ablation (`evaluation/bootstrap.py`)
- **Storm bootstrap** (`config/evaluation.yaml`): 2,000 resamples of the 230 validation storms
  with replacement, keeping all counties of a drawn storm (counties in one storm share weather and
  utility response, so rows are not independent; a row bootstrap would give falsely narrow
  intervals, which `tests/test_bootstrap.py` checks). Comparisons are **paired**: model minus
  reference on the same resample. 95% percentile intervals; an interval that excludes 0 is called
  a result, otherwise "no clear difference".
- **Ablation set `full_no_noaa`**: `full` minus `fc_duration_h` and `fc_storm_type`, the two `fc_`
  columns derived from NOAA reports rather than weather. Decision rule: if dropping them makes no
  clear difference, drop them from `full` (cleaner perfect-forecast story); if it clearly hurts,
  keep them but report the share of the gain they carry as partly post-hoc.
- Every model's validation predictions are now saved (`results/metrics/predictions_val.parquet`),
  also the input for the predicted-vs-actual maps.
- **Results** (`results/metrics/bootstrap_diffs_val.parquet`; 230 storms; difference in
  percentage points, 95% interval):
  - full log vs. climatology median: better on all three metrics (MAE −0.10 [−0.19, −0.04],
    RMSE −0.25 [−0.42, −0.03], top decile −0.57 [−1.19, −0.03]).
  - full raw vs. climatology mean: better on RMSE (−0.50 [−0.91, −0.06]) and top decile
    (−1.63 [−2.97, −0.53], −16%); MAE not distinguishable (−0.07 [−0.22, +0.08]).
  - full raw vs. persistence: better on all three.
  - pre_storm vs. climatology: no clear difference on any metric (raw is even worse on MAE).
    Without the weather forecast, the features add nothing over county averages.
  - full vs. pre_storm: better on all metrics for both transforms, so the forecast is what helps.
  - **Ablation: dropping `fc_duration_h` + `fc_storm_type` makes no clear difference** for either
    transform. Borderline for log (about 1.5–1.9% worse, worse in 96% of resamples, intervals
    just touching 0); clearly nothing for raw. Without them, `fc_max_gust` takes over their gain.
  - **Applied:** both columns moved to the `drop` list in `config/features.yaml` (no
    categorical features remain); `full` is now 36 features and the ablation set is removed.
    The fixed-level categorical code stays and is still tested, so `fc_storm_type` can return
    with one config edit. The comparisons above used the 38-feature `full`; the new `full` is
    the old `full_no_noaa` (same columns, same seed), so its scores are that model's:
    raw MAE 2.430 / RMSE 4.573 / top decile 8.850, log 1.876 / 5.175 / 11.977.
    Bootstrap rerun for the 36-feature `full` (difference, 95% interval, percentage points):
    - raw vs. climatology mean: RMSE −0.54 [−1.00, −0.01] (−10.6%), top decile −1.50
      [−3.05, −0.31] (−14.5%); MAE no clear difference.
    - log vs. climatology median: MAE −0.08 [−0.14, −0.03], RMSE −0.17 [−0.31, −0.01];
      top decile no clear difference (−0.35 [−0.84, +0.07]).
    - raw vs. persistence: better on all three (RMSE −29.7%).
    - full vs. pre_storm: better on all three metrics for both transforms.
  - **Phase 2 verdict on 2023:** each full model beats the baseline targeting the same statistic
    on two of three metrics and is never worse; the margin is modest and comes from the weather
    forecast (pre_storm alone is no better than county averages). Still to confirm on 2024.

## 2026-10-26 — Phase 2 LightGBM point model (`models/lgbm_point.py`, `config/models/lgbm_point.yaml`)
- **File name (deviation):** roadmap says `models/baseline.py`; named `lgbm_point.py` instead, since
  "baseline" already means the trivial climatology/persistence models in `models/naive.py`.
- **Target transforms compared:** raw `peak_frac` (L2 → predicts the conditional mean) vs.
  `log(peak_frac + 1e-4)` (L2 → roughly the conditional median). Not `log1p`: on a fraction whose
  median is 0.005, `log1p(y) ≈ y`, so it changes nothing. ε = 1e-4 is ~1/50 of the median and keeps
  the 1.6% exact zeros finite. Predictions are mapped back and clipped to [0, 1].
- **Both feature sets** (`full`, `pre_storm`) × both transforms = 4 models, each tuned on its own.
- **Tuning:** 3 × 3 grid over `num_leaves` {15, 31, 63} × `min_child_samples` {20, 50, 100};
  fixed learning rate 0.03, row/column subsampling 0.8, L2 regularisation 1, up to 5,000 rounds
  with early stopping after 200. Early stopping **and** the grid choice use the model's own
  training loss on 2023; we do not tune to a metric the model was not trained for. All metrics
  are still reported on the original scale.
- **Caveat:** 2023 is used for early stopping and grid selection, so LightGBM's 2023 scores are
  slightly optimistic next to the untuned baselines. The unbiased comparison is the one-time 2024
  test run at the end of Phase 2.
- `deterministic=True`, `force_row_wise=True`, seed 535 → reruns give identical models.
- Results: `results/metrics/lgbm_point_val.parquet` (+ full grid and gain importance).
  Validation 2023, n = 2,519; errors in percentage points of county customers. Each model is
  compared with the baseline that targets the same statistic (raw/L2 -> mean, log -> median):

  | model | MAE | RMSE | MAE top decile | bias | vs. its baseline (MAE / RMSE / top decile) |
  |---|---|---|---|---|---|
  | lgbm full raw | 2.388 | **4.611** | **8.714** | +0.385 | −3% / −10% / −16% vs. clim. mean |
  | lgbm full log | **1.849** | 5.098 | 11.757 | −1.533 | −5% / −5% / −5% vs. clim. median |
  | lgbm pre_storm raw | 2.559 | 4.928 | 9.691 | +0.352 | +4% / −4% / −6% vs. clim. mean |
  | lgbm pre_storm log | 1.933 | 5.268 | 12.213 | −1.573 | −1% / −1% / −1% vs. clim. median |

- **Reading:** LightGBM beats the matching baseline on every metric (full set), but by small
  margins, on the block it was tuned on. The weather forecast is worth little on top of pre-storm
  information (full vs. pre_storm RMSE −6%). Not yet tested for significance (bootstrap over storms).
- **Importance (gain):** `fc_max_gust` is first in both full models (physically sensible).
  `fc_duration_h` is second/third: it is the NOAA report span of the storm cluster, so it partly
  counts damage reports (more downed lines -> more reports -> longer span). Needs an ablation.
  Pre-storm models lead with season/hour (`cal_doy_sin`, `cal_hour`), i.e. storm type by season.

## 2026-10-26 — Phase 2 metrics and trivial baselines
- **Metrics** (`evaluation/metrics.py`), always on the original `peak_frac` scale whatever the model
  trains on: MAE, RMSE, bias, and **MAE on the top decile**, defined as the rows whose *true*
  `peak_frac` is at or above the evaluation block's 90th percentile. Chosen over "top 10% of
  storms" because crews are sent to counties, and the big county outages are what matter; a model
  that predicts "small" everywhere scores well on plain MAE (median `peak_frac` is 0.5%) and is
  exposed only here. Alternative: rank storms by total customers out; kept as an option for later.
- **Climatology** (`models/naive.py`): the county's mean, and separately median, `peak_frac` over
  its training storms. Counties with < 5 training storms use their state's value. Both stats are
  reported because the target is heavily skewed: the median is MAE-optimal, the mean RMSE-optimal.
  Not `hist_mean_frac_365d`: that is an everyday outage rate, not a storm peak (a strawman).
- **Persistence**: the county's most recent storm whose label window ended strictly before this
  storm's issue time; falls back to mean climatology. It may use earlier storms from the same
  evaluation year (their outcome is known by then), the same rule as `hist_storm_peak_*`.
  `tests/test_baselines.py` checks that labels at or after issue time cannot change a prediction.
- Scored on the 2023 validation block only; 2024 stays untouched until the final run.
  Results: `results/metrics/baselines_val.parquet`. Validation 2023, n = 2,519 rows (252 in the top
  decile); errors in percentage points of county customers:

  | model | MAE | RMSE | MAE top decile | bias |
  |---|---|---|---|---|
  | climatology (mean) | 2.455 | **5.114** | **10.346** | +0.036 |
  | climatology (median) | **1.952** | 5.344 | 12.322 | −1.536 |
  | persistence | 2.817 | 6.502 | 10.695 | −0.128 |

  Persistence never needed its fallback (every 2023 county-storm had an earlier storm).
  **Bar for LightGBM:** MAE < 1.95, RMSE < 5.11, top-decile MAE < 10.35, all on the same block.

## 2026-10-26 — FIX: history features leaked the future for storms issued before 2019
- The panel builder indexes the outage series from 2019-01-01. The storm issued
  2018-12-31 05:30 got slot index −74, and `vals[0:-74]` in `history_features` took almost the
  whole 2019–2024 series instead of nothing. All `hist_*` features of its 37 rows (train block
  only) were computed from the future.
- Found because the train block showed 0.0% missing `hist_*` where ~0.3% was expected.
- Fix: clamp the index at 0 in `features/build.py` (no history → NaN, `hist_missing_frac_365d` = 1).
  Regression test in `tests/test_leakage.py`; the old leakage test only used positive indices.
- Panel rebuilt with `make data`. No effect on val/test rows.

## 2026-10-26 — Phase 2 feature sets (`config/features.yaml`, `src/outage/features/tabular.py`)
- **Selected by prefix** (`county_`, `hist_`, `pre_`, `fc_`, `cal_`) minus a drop list with a
  reason per column. Never listed by hand in model code. Keys, metadata and labels carry no
  feature prefix, and a second guard (`NEVER_FEATURES`, checked against `panel.LABEL_COLS`)
  raises if one is ever selected. `tests/test_features.py` pins the exact lists below, so changing
  what a model sees has to be a visible edit.
- **Two sets, every model runs on both:** `full` (38 features) and `pre_storm` (24: no `fc_*`).
  The gap measures what the perfect-forecast weather is worth.
- **Dropped (6):**
  - `pre_weather_hours`, `fc_weather_hours` — bookkeeping (hours fetched), not weather.
  - `hist_days_available` — 365 for every storm after early 2020; only says where in early 2019 a
    storm falls, i.e. a disguised date.
  - `cal_year` — a time split asks trees to extrapolate to an unseen year.
  - `pre_pressure_last`, `fc_min_pressure` — absolute *surface* pressure mostly encodes county
    elevation (a county ID in disguise); the 24h change and `fc_pressure_drop` keep the signal.
    Alternative: keep them and let lat/lon absorb elevation; rejected as a likely spurious split.
- **`fc_storm_type` is categorical with fixed levels** = sorted `targets.yaml` event types, so
  LightGBM's integer codes are identical in every split, storm and the demo app. An unknown type
  raises instead of becoming a new code.
- Note: `fc_storm_type` and `fc_duration_h` come from NOAA event types and times, i.e. they are part
  of the perfect-forecast assumption, and they leave with the `fc_` group in `pre_storm`.

## 2026-10-26 — Phase 2 splits (`config/splits.yaml`, `src/outage/evaluation/splits.py`)
- **Unit of splitting is the storm.** Counties in one storm share its weather and the utility's
  response; a storm on both sides of a split leaks the answer. Every split is checked with
  `assert_storm_disjoint`; `tests/test_splits.py` also rejects a row-level split.
- **Primary: time split by storm issue year (UTC).** Train 2019–2022, validate 2023 (early stopping,
  tuning), test 2024 (touched once). `final=True` retrains on 2019–2023 for the test run. Chosen
  over random grouped CV because `hist_*` features and utility behaviour drift over time, and
  because it matches how the model would be used (trained on the past, run on the next storm).
- **Boundary purge.** A storm issued late in one block whose label window runs past Jan 1 of the
  next block is dropped from the earlier block (e.g. issued Dec 30 2023, labels end Jan 3 2024),
  so no training label is measured during the period being predicted. Train→train boundaries are
  not purged. **Purged storms on the real panel: 0.** Train labels end 2022-10-18 (EAGLE-I stops
  2022-11-12) and val labels end 2023-12-24, so nothing crosses a boundary today. The rule stays
  as a guard for when years or states are added.
- **Storms issued before the first study year join train.** A storm whose first event is on
  Jan 1, 2019 is issued (24h earlier) on Dec 31, 2018. The first run silently left one such
  storm (37 rows) in no block; it now goes to train, any storm in no block is reported, and a
  test checks that blocks + purged + unassigned rows add up to the whole panel.
- **Secondary: GroupKFold (5 folds) on `storm_id`**, over 2019–2023 only, minus storms whose
  labels reach into 2024. Looser than the time split (it trains on later years), so it is a
  stability check on the time-split result, not the headline number.
- **Sizes (rows / storms):** train 12,707 / 1,039 · val 2,519 / 230 · test 2,903 / 240.
  Final run: train 15,226 / 1,269 · test 2,903 / 240. Grouped CV: 5 folds of ~3,045 rows /
  ~254 storms each. Test is 16% of rows.
- Note: 2022 is short (EAGLE-I ends Nov 12, 2022), so the train block has no late-2022 storms.

## 2026-10-15 — Phase 1 data pipeline

### Lead time and weather (DEVIATION from roadmap)
- **Issue time = window start = first NOAA event begin − 24h.** The prediction is made here.
  The roadmap's wording ("features available 24h before the window starts") would put the
  cutoff 48h before the storm; we read the 24h pad as the lead time itself.
- **Non-weather features use only data strictly before issue time** (outage history, current
  outages, past storms whose label window had ended, observed pre-storm weather). Enforced by
  `tests/test_leakage.py`.
- **Storm-time weather is a "perfect forecast" (`fc_*` features):** observed Open-Meteo
  reanalysis over [issue time, last event end + 6h] stands in for the forecast a utility would
  have. This overstates real-world skill; say so in the report.
- **Comparison model (pre-storm only):** the same model with every `fc_*` column dropped. The gap
  between the two measures what a forecast is worth. Archived forecasts (Open-Meteo Historical
  Forecast) remain a possible robustness check for the years they cover.
- **Post-hoc NOAA fields are never features:** footprint membership, event counts, magnitudes,
  damage. Reports are filed after the fact and many Thunderstorm Wind reports describe downed
  power lines (label leakage). `fc_storm_type` (dominant event type) is kept as part of the
  forecast group.

### Customer denominators
- **Fixed per county for all years: median 2024 EAGLE-I `total_customers`.** EIA-861 reports by
  utility/state, not county; allocating it is not worth it for a ~1%/yr error.
- **Exception: Hamilton NY.** EAGLE-I lists 2,566 customers but reports up to 7,289 out (also in
  2024 itself). Its denominator is raised to the largest outage ever reported (7,289). Rule:
  denominator = max(2024 total, max customers_out 2019–2024); only Hamilton is affected.

### Grid rebuild (`rebuild_grid.py`)
- 150 counties (from TIGER, not EAGLE-I) × every 15-min slot 2019–2024 = 31.5M rows.
- Four states per slot: observed / blank (NaN) / absent with feed up (0) / feed down (NaN).
- **Feed down** = a slot with no rows nationally, or fewer than 25% of the rolling 7-day median
  national row count. 5,206 slots (2.5%): mostly Nov 13 – Dec 31 2022 and Dec 31 2019–21.
- Off-grid timestamps are floored to the 15-min bucket (no duplicates result).

### Storm definition (`noaa.py`, `storm_windows.py`)
- Event types: roadmap list **plus Strong Wind and Tropical Depression** (NOAA files damaging
  sub-advisory winds as Strong Wind). No "Hurricane" events exist in NJ/NY/PA 2019–24; Isaias is
  Tropical Storm + Thunderstorm Wind.
- NOAA times are local standard time (`EST-5` everywhere here) → UTC = local + 5h.
- **NWS zones → counties by name.** All 197 zones used in NJ/NY/PA lie in one county and are
  named after it ("EASTERN BERGEN"); the code raises if a zone ever matches 0 or 2+ counties.
  The NWS correlation file was not needed.
- **Clustering:** events join if within 12h of each other AND in the same/adjacent county.
  Clusters longer than 72h are split at their largest internal gap (only 1 split was needed).
  Result: 1,532 storms; median 1 event-hour, p90 13h, max 107h (one continuous winter event).
- Counties per storm: footprint + 1 ring of adjacent counties (37% of rows are footprint).
- **Back-to-back storms:** close storms merge via clustering. Otherwise a county's label window
  is truncated at the next storm *that has an event in that county* (13% of rows).
- Adjacency is computed from TIGER polygons (500 m buffer), so water neighbours count
  (Monmouth–Richmond). 812 directed pairs, no isolated counties.

### Labels (`labels.py`)
- **Peak is searched in [first event − 3h, last event + 24h]**, not the whole 5-day window: in
  the full window 41% of peaks landed >24h after the storm (unrelated later outages).
- Customer-hours run from label start to the end of this outage episode (restoration time, or
  the end of the peak search window for small peaks), never past the truncated label end.
- Restoration: from peak to first slot ≤ 5% of peak, on the full grid, censored at 168h.
  No label if peak < 1% of customers or < 100 customers. Missing slots never count as restored.
- **Stale feed:** an unchanged non-zero value for ≥ 12h between peak and restoration marks the
  restoration label unusable (0.4% of restoration labels).

### Exclusions (`coverage.py`; tally in `data/processed/exclusions.csv`)
- **Flag A coverage threshold stays at 0.80.** No state-year falls below it (PA 2022 = 0.88 is the
  lowest). The two coverage files agree on 2018–2022; 2023 comes from the 2023 release; **2024
  has no coverage file, so Flag A cannot fire for 2024**.
- Flag B split in two: *flatline* (exactly zero all window while a neighbour in the same storm
  peaks > 2%) and *all_missing* (no data at all) — different failures.
- Added Flag C *missing_data* (> 10% of the peak window missing) and Flag D *residual*
  (outages at label start already ≥ 50% of the peak, peak ≥ 0.5%: an earlier event's tail).
- Added Flag E *shared_peak* (2026-10-26): when two storms' windows overlap in a county, both
  could pick the same peak slot (13% of rows did), counting one outage twice. The peak is kept
  for one owner -- a storm with an event in the county beats a buffer storm, then the latest
  storm that started before the peak -- and the other rows are dropped (1,378 rows, 6.7%).
- **Final panel (with weather): 20,630 storm-county rows; excluded 2,501 (12.1%): flatline 165,
  all_missing 268, missing_data 309, residual 428, shared_peak 1,378 (flags overlap). Kept
  18,129 rows, 1,509 storms; 6,715 usable restoration labels. Every kept row has weather.**

### Spiky peaks (flag only, not excluded)
- 9% of peaks >= 5% of customers do not hold for an hour (e.g. Sullivan PA jumps 4 -> 3,272 ->
  1,129 within 30 min). Some are fast automatic restorations, some feed glitches; we can't tell
  them apart. Added `peak_sustained_1h` (highest level held for a full hour) and `peak_spiky`
  (sustained < 25% of the peak; 1,683 rows, 162 with peak >= 5%). Phase 2 should check results
  with `peak_sustained_1h` as the target or with spiky rows removed.

### Reverse check (`reverse_check.py`)
- 6,004 county-days reach >= 5% of customers out; 2,394 (40%) fall outside every storm window
  (~200 days a year). Mostly small rural counties, where 5% is a few hundred customers (one
  feeder: equipment, vehicles, heat). 427 such county-days exceed 5,000 customers. These are
  NOAA reporting gaps or non-weather outages and are not in the panel. Report as a limitation:
  the model only covers outages tied to a NOAA-reported storm.

### Weather fetch (`weather.py`)
- Open-Meteo archive API, county representative point, 7 hourly variables (temperature,
  precipitation, snowfall, wind, gusts, surface pressure, soil moisture 0–7cm), knots, UTC.
- Only days around storms are fetched ([issue − 72h, last event + 24h], merged with 14-day gaps):
  ~5,050 requests / ~8,200 API calls, paced under the free-tier limits (~1¾ h). Cached per
  county and resumable.

## 2026-10-13 — Phase 0 setup choices
- States are identified by **2-digit FIPS** (34/36/42), never by name: names differ across EAGLE-I, NOAA and Census files.
- EAGLE-I FIPS are stored as **5-char zero-padded strings**. CSV sniffers read `01001` as integer `1001`.
- EAGLE-I parquet is written **per year** (`eaglei_{year}.parquet`), not one file, so a single bad year can be re-converted and inspected.
- `torch` is **deferred to Phase 3** to keep the base environment light (CUDA wheels are ~2 GB on Linux).
- Linting: ruff + black via pre-commit, plus a 2 MB large-file guard so data can't be committed by accident.

## RESOLVED — open items from Phase 0
- [x] Timezone of EAGLE-I `run_start_time`: UTC (Phase 0).
- [x] Per-county customer totals: 2024 only; fixed denominator (above).
- [x] Lead-time rule vs. weather source: perfect-forecast assumption + pre-storm-only comparison (above).

## 2026-10-13 — EAGLE-I conversion findings
- All six years converted to per-year parquet (2019–2024, ~150M rows total).
- 2019–2022 contain rows with a BLANK customers-out field (4–8% of rows per year;
  2020 study states: PA 42,145 / NY 7,454 / NJ 7,476). Verified these are blank in the
  source CSV, not parse failures. Kept as NULL. Treated as "not observed", never zero —
  distinct from absent rows (which EAGLE-I omits when the count is zero).
- 2019–2021 files end at Dec 31 00:00 (only the midnight snapshot on Dec 31).
- 2022 file ends 2022-11-12 18:30. No data Nov 13 – Dec 31 2022; storms in that gap
  (incl. Winter Storm Elliott, Dec 23–26) are out of scope.
- 2023 and 2024 have no blanks and run to Dec 31 23:45. 2024 adds `total_customers`
  (renamed customers column: `sum` → `customers_out`).

   - Isaias plot (results/figures/phase0_isaias_gate.png): sharp rise 15–19 UTC Aug 4, 4–5 day
     restoration tail. Some flat plateaus suggest stale utility feeds — watch for this when
     computing restoration_hours in Phase 1.
