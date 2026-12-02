.PHONY: setup test lint fmt download noaa tiger convert-eaglei sanity data weather weather-plan era5 era5-plan grids train quantile cnn final-dist copula final-copula restoration final-restoration decision final-decision results failure final-failure crew-maps demo-data eval figures all app app-dev

PY := uv run python

setup:            ## install env + git hooks
	uv sync
	uv run pre-commit install

test:             ## run the test suite (PyTorch tests in a second process: tests/conftest.py)
	uv run pytest -q
	OUTAGE_TORCH_TESTS=1 uv run pytest -q tests/torch

lint:
	uv run ruff check src tests scripts

fmt:
	uv run ruff check --fix src tests scripts
	uv run black src tests scripts

# ---------- Phase 0: downloads ----------
noaa:             ## NOAA Storm Events details, 2019-2024
	$(PY) -m outage.data.download_noaa

tiger:            ## Census TIGER/Line 2023 counties
	$(PY) -m outage.data.download_tiger

download: noaa tiger
	@echo "EAGLE-I comes via Globus (manual) -- see README 'Phase 0'."

convert-eaglei:   ## EAGLE-I CSVs -> per-year parquet
	$(PY) -m outage.data.download_eaglei

sanity:           ## quick text sanity report (the notebook has the plots)
	$(PY) scripts/sanity_check.py

# ---------- Phase 1: data pipeline ----------
data:             ## everything except the weather download -> data/processed/panel.parquet
	$(PY) scripts/build_dataset.py

weather-plan:     ## how many Open-Meteo requests are still needed (fetches nothing)
	$(PY) -m outage.data.weather --dry-run

weather:          ## fetch hourly weather for storm windows (needs internet; resumable)
	$(PY) -m outage.data.weather

era5-plan:        ## what the ERA5 grid download would fetch (fetches nothing)
	$(PY) -m outage.data.download_era5 --plan

era5:             ## Phase 3 CNN weather grids: ERA5 from Copernicus (~/.cdsapirc; resumable; overnight)
	$(PY) -m outage.data.download_era5 $(ARGS)

grids:            ## 9x9 ERA5 weather patch per storm-county (after `make era5`; ~5 min)
	$(PY) -m outage.features.grids $(ARGS)

# ---------- Phase 2+: models, evaluation, figures ----------
train:            ## fit every model on 2019-2022, tuned on 2023, never touching 2024 (~11 min; `ARGS=--quick` = Phase 2 only, ~1 min)
	$(PY) scripts/train_all.py $(ARGS)

quantile:         ## Phase 3 alone: quantile models, ensembles, conformal correction, CRPS (~10 min; after `make train ARGS=--quick`)
	$(PY) -m outage.models.quantile

cnn:              ## Phase 3 CNN on weather patches vs the same network without them (after `make grids` and `make quantile`; ~30-60 min)
	$(PY) -m outage.models.cnn

final-dist:       ## ONE-TIME 2024 test of the Phase 3 forecasts (after `make quantile` and `make cnn`; ~15 min)
	$(PY) -m outage.evaluation.final_test_dist $(ARGS)

copula:           ## Phase 4 Gaussian copula: fit on 2019-2022, score and choose on 2023, figures (after `make quantile`; ~1.5 min)
	$(PY) -m outage.models.copula
	$(PY) -m outage.evaluation.copula_val
	$(PY) -m outage.viz.copula

final-copula:     ## ONE-TIME 2024 test of the Phase 4 copula (after `make copula` and `make final-dist`; ~3 min)
	$(PY) -m outage.evaluation.final_test_copula $(ARGS)

restoration:      ## Phase 5 restoration hours given the peak: fit on 2019-2022, score and choose on 2023 (~1 min)
	$(PY) -m outage.models.restoration
	$(PY) -m outage.evaluation.restoration_val

final-restoration: ## ONE-TIME 2024 test of the Phase 5 restoration model (after `make restoration` and `make final-dist`; ~1 min)
	$(PY) -m outage.evaluation.final_test_restoration $(ARGS)

decision:         ## Phase 6 decision layer on 2023: regret of every crew policy vs the hindsight oracle (after `make copula` and `make restoration`; ~5-10 min)
	$(PY) -m outage.evaluation.decision_val $(ARGS)

final-decision:   ## ONE-TIME 2024 test of the Phase 6 decision layer (after `make decision`, `make final-copula`, `make final-restoration`)
	$(PY) -m outage.evaluation.final_test_decision $(ARGS)

results:          ## Phase 7: every results table with 95% storm intervals, the figures, docs/results.md (from results files only; ~1 min)
	$(PY) -m outage.evaluation.full_eval
	$(PY) -m outage.viz.results
	$(PY) -m outage.evaluation.results_doc

failure:          ## Phase 7 failure analysis on 2023: storms the distributional plan lost, declared hypotheses (seconds)
	$(PY) -m outage.evaluation.failure

final-failure:    ## ONE-TIME 2024 test of the Phase 7 failure hypotheses (after `make failure`), then docs/results.md
	$(PY) -m outage.evaluation.final_test_failure $(ARGS)
	$(PY) -m outage.evaluation.results_doc

crew-maps:        ## Phase 7 crew maps of four storms (needs the Phase 3-5 models; ~1-2 min)
	$(PY) -m outage.viz.crew_maps $(ARGS)

demo-data:        ## Phase 9 demo files -> app/public/data (plans checked vs Phase 6; needs the models)
	$(PY) -m outage.demo.export $(ARGS)

eval:             ## storm bootstrap + robustness reruns on 2023 (`make eval ARGS=--quick` skips robustness)
	$(PY) scripts/run_experiment.py $(ARGS)

figures:          ## SHAP, predicted-vs-actual maps, playback pages, storm MP4, calibration plot
	$(PY) scripts/make_figures.py $(ARGS)

all: train eval figures   ## the whole Phase 2 + 3 chain after `make data`

# ---------- later phases (placeholders) ----------
app:              ## Phase 9 demo: build and serve on http://localhost:4173 (needs Node 20+ and `make demo-data`)
	cd app && npm ci && npm run build && npm run preview

app-dev:          ## Phase 9 demo with hot reload on http://localhost:5173
	cd app && npm install && npm run dev
