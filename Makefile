.PHONY: setup setup-frontend fetch-data build-twin train eval explain export-data dashboard build-dashboard

setup:
	pip install -r requirements.txt

setup-frontend:
	cd src/dashboard && npm install

fetch-data:
	python -m src.data.bulk_fetcher
	python -m src.data.preprocessor
	python -m src.data.episode_builder

build-twin:
	python -m src.twin.degradation_fitter
	python -m src.twin.fuel_model
	python -m src.twin.validator

pipeline:
	python -m src.pipeline

pipeline-quick:
	set F1_QUICK=1&& python -m src.pipeline --timesteps 50000

train:
	python -m src.agent.trainer

eval:
	python -m src.agent.evaluator

explain:
	python -m src.explainability.evaluator

export-data:
	python -m src.data.exporter

dashboard:
	cd src/dashboard && npm run dev

build-dashboard:
	cd src/dashboard && npm run build
