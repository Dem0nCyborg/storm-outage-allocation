.PHONY: setup test lint fmt download noaa tiger convert-eaglei sanity data weather weather-plan train quantile eval figures all app

PY := uv run python

setup:            ## install env + git hooks
	uv sync
	uv run pre-commit install

test:             ## run the test suite
	uv run pytest -q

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

# ---------- Phase 2+: models, evaluation, figures ----------
train:            ## fit every model on 2019-2022, tuned on 2023, never touching 2024 (~11 min; `ARGS=--quick` = Phase 2 only, ~1 min)
	$(PY) scripts/train_all.py $(ARGS)

quantile:         ## Phase 3 alone: quantile models, ensembles, conformal correction, CRPS (~10 min; after `make train ARGS=--quick`)
	$(PY) -m outage.models.quantile

eval:             ## storm bootstrap + robustness reruns on 2023 (`make eval ARGS=--quick` skips robustness)
	$(PY) scripts/run_experiment.py $(ARGS)

figures:          ## SHAP, predicted-vs-actual maps, playback pages, storm MP4, calibration plot
	$(PY) scripts/make_figures.py $(ARGS)

all: train eval figures   ## the whole Phase 2 + 3 chain after `make data`

# ---------- later phases (placeholders) ----------
app:
	uv run streamlit run app/streamlit_app.py
