PY ?= python

.PHONY: setup data synthetic eda train forecast segments dropout all test notebooks dashboard api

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

segments:
	$(PY) -m hei.models.segmentation

dropout:
	$(PY) -m hei.models.dropout

forecast:
	$(PY) -m hei.models.demand

notebooks:
	jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

test:
	$(PY) -m pytest -q

all: data synthetic eda train forecast segments dropout

dashboard:
	streamlit run app/dashboard.py

api:
	uvicorn app.api:app --reload
