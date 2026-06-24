CONFIG ?= configs/default.yaml

.PHONY: install data train fleet eval serve test smoke docker clean

install:          ## install deps + editable package
	pip install -r requirements-dev.txt && pip install -e .

data:             ## generate the clean reference corpus
	python -m scripts.generate_reference --config $(CONFIG)

train:            ## train detector + fit the reference DriftMonitor
	python -m fleetsentinel.train_detector --config $(CONFIG)

fleet:            ## simulate the fleet + per-site drift report
	python -m scripts.run_fleet --config $(CONFIG)

eval:             ## drift-vs-accuracy correlation + alarm precision/recall
	python -m fleetsentinel.evaluate --config $(CONFIG) --out runs/fleet/sites.csv

serve:            ## FastAPI on :8002
	python -m fleetsentinel.serve --config $(CONFIG)

test:             ## unit + API tests
	pytest -q

smoke:            ## whole pipeline on a tiny CPU config
	python -m scripts.generate_reference --config configs/smoke.yaml && \
	python -m fleetsentinel.train_detector --config configs/smoke.yaml && \
	python -m fleetsentinel.evaluate --config configs/smoke.yaml

docker:           ## build serving image
	docker build -t fleetsentinel:0.1.0 .

clean:
	rm -rf data data_demo data_smoke runs runs_demo runs_smoke **/__pycache__ .pytest_cache
