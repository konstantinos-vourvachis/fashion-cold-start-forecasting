PY ?= python
VENV ?= .venv
.PHONY: setup lint test demo reproduce dashboard dashboard-demo clean
setup:
	$(PY) -m venv $(VENV) && . $(VENV)/bin/activate && pip install -U pip && pip install -e ".[dev]"
lint:
	ruff check src tests app
test:
	$(PY) -m pytest
demo:  ## offline end-to-end run on a procedural catalogue (no network, ~2-4 min on CPU)
	$(PY) -m fcs.pipeline --config configs/smoke.yaml
reproduce:  ## full benchmark: downloads the open catalogue + CLIP weights, simulates sales, trains all models
	$(PY) -m fcs.pipeline --config configs/full.yaml
dashboard:
	streamlit run app/streamlit_app.py
dashboard-demo:
	FCS_REPORTS=reports_smoke streamlit run app/streamlit_app.py
clean:
	rm -rf cache cache_smoke data/interim data/interim_smoke mlflow*.db mlruns .pytest_cache
