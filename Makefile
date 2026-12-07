PY ?= python

.PHONY: setup data synthetic eda train forecast all test notebooks

setup:
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .

data:
	$(PY) -m hei.data.download

synthetic:
	$(PY) -m hei.data.synthetic

eda:
	$(PY) -m hei.viz.eda_figures

train:
	$(PY) -m hei.models.cancellation

forecast:
	$(PY) -m hei.models.demand

notebooks:
	jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

test:
	$(PY) -m pytest -q

all: data synthetic eda train forecast
