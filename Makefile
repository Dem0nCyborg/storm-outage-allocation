.PHONY: setup test lint fmt download noaa tiger convert-eaglei sanity data weather weather-plan era5 era5-plan grids train quantile cnn final-dist copula final-copula restoration final-restoration decision final-decision eval figures all app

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

eval:             ## storm bootstrap + robustness reruns on 2023 (`make eval ARGS=--quick` skips robustness)
	$(PY) scripts/run_experiment.py $(ARGS)

figures:          ## SHAP, predicted-vs-actual maps, playback pages, storm MP4, calibration plot
	$(PY) scripts/make_figures.py $(ARGS)

all: train eval figures   ## the whole Phase 2 + 3 chain after `make data`

# ---------- later phases (placeholders) ----------
app:
	uv run streamlit run app/streamlit_app.py
