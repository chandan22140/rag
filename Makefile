PYTHON ?= python
export PYTHONPATH := src
CONFIG ?= configs/finance.yaml
EXPERIMENT_CONFIG ?= configs/experiments.yaml
EXPERIMENT_ID ?= finance-mvp

.PHONY: setup download ingest index benchmark report serve test demo
setup:
	$(PYTHON) -m pip install -e '.[dev,api,pdf]'
download:
	$(PYTHON) scripts/download_documents.py --domain $(or $(DOMAIN),finance)
ingest:
	$(PYTHON) scripts/ingest.py --config $(CONFIG)
index:
	$(PYTHON) scripts/build_indexes.py --config $(CONFIG)
benchmark:
	$(PYTHON) scripts/run_evaluation.py --config $(EXPERIMENT_CONFIG) --experiment-id $(EXPERIMENT_ID)
report:
	$(PYTHON) scripts/generate_report.py --experiment-id $(EXPERIMENT_ID)
serve:
	$(PYTHON) -m uvicorn api.app:app --host 0.0.0.0 --port 8000
test:
	$(PYTHON) -m unittest discover -s tests -v
demo:
	$(PYTHON) scripts/experiments_finance_mvp.py

