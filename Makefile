# Data Science & ML starter. On Windows, run these from Git Bash (see README), or use the python commands shown.
# Add your own targets below (for example: describe, split, baseline, train, test-once).
PY ?= $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || ([ -x .venv/Scripts/python.exe ] && echo .venv/Scripts/python.exe) || echo python3)

.PHONY: setup doctor data test

setup:            ## make a virtual environment and install the libraries
	python3 -m venv .venv || python -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

doctor:           ## check your laptop is ready, with the fix for anything missing
	$(PY) tools/doctor.py

raw:              ## make your own data in data/raw from the seed in ttrp.json
	$(PY) .ttrp/make_data.py

data:             ## build the dataset (the example only loads and checks orders.csv)
	$(PY) -m src.build_dataset --source events

test:             ## run every test, the same way GitHub Actions does
	$(PY) .ttrp/run_tests.py

.PHONY: split baseline
split:
	$(PY) -m src.split

baseline:
	$(PY) -m src.baseline

MODEL ?= logreg
.PHONY: train
train:
	$(PY) -m src.train $(MODEL)
	$(PY) -m src.boost

.PHONY: score
score:
	$(PY) -m src.score --source events

.PHONY: serve
serve:
	$(PY) -m uvicorn src.service:app --host 0.0.0.0 --port 8000
.PHONY: freeze test-once
freeze:
	$(PY) -m src.test_once --freeze

test-once:
	$(PY) -m src.test_once
