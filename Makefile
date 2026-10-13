.PHONY: setup test lint fmt download noaa tiger convert-eaglei sanity data train eval app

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

# ---------- later phases (placeholders) ----------
data:
	$(PY) scripts/build_dataset.py
train:
	$(PY) scripts/train_all.py
eval:
	$(PY) scripts/run_experiment.py
app:
	uv run streamlit run app/streamlit_app.py
