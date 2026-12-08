.PHONY: setup models samples dev start test test-backend test-models test-precision3d test-frontend benchmark-thorough lint typecheck build api-types e2e e2e-media gvhmr-setup sam3-check sam3-setup sam3-smoke benchmark-trackers

PY := backend/.venv/bin/python

setup:            ## install everything (venv, npm, default models)
	./scripts/setup.sh

models:           ## download default model weights
	$(PY) scripts/download_models.py

samples:          ## fetch CC-licensed dance clips for tests/benchmarks
	$(PY) scripts/fetch_samples.py

dev:              ## development: API :8000 (auto-reload) + Vite :5173
	./start.sh --dev

start:            ## production: build UI if needed, serve UI + API on :8000
	./start.sh

test: test-backend test-frontend

test-backend:
	cd backend && .venv/bin/python -m pytest -q -m "not models and not slow"

test-models:      ## real model inference + full-pipeline tests on sample footage
	cd backend && .venv/bin/python -m pytest -q -m "models or slow"

benchmark-thorough: ## local labeled Full-with-retries versus Heavy runs
	cd backend && .venv/bin/python -m pytest -q -s tests/test_thorough_model_benchmark.py

test-frontend:
	cd frontend && npm test

test-precision3d: ## real Thorough + Heavy inference: Precision 3D controls, occlusion, injected changes (~7 min on an M1)
	cd backend && .venv/bin/python -m pytest -q -s --basetemp=/tmp/dancevision-p3d tests/test_e2e_pipeline.py -k precision3d

lint:             ## ruff lint (the code is NOT ruff-format clean: do not reformat whole files)
	cd backend && .venv/bin/ruff check app tests engines ../scripts/pose_coverage.py ../scripts/sam3_smoke.py ../scripts/benchmark_trackers.py ../scripts/tracker_contact_sheet.py

typecheck:
	cd frontend && npm run typecheck

build:
	cd frontend && npm run build

api-types:        ## regenerate frontend/src/types/api.gen.ts from the backend schemas
	./scripts/gen_api_types.sh

e2e:              ## browser end-to-end test against a running app (./start.sh), uses installed Chrome
	cd frontend && npm run e2e

e2e-media:        ## create the browser test's performance clip (dancer 5 cropped from the Hiplet sample) if missing
	test -f data/benchmarks/e2e/performance_dancer5.mp4 || ./scripts/make_e2e_media.sh

gvhmr-setup:      ## optional GVHMR 3D engine in its own environment (data/engines/gvhmr); gated files are downloaded by hand
	./scripts/setup_gvhmr.sh

sam3-check:       ## report whether SAM 3's supported runtime (Linux + NVIDIA CUDA 12.6+) and checkpoint are present
	./scripts/setup_sam3.sh --check

sam3-setup:       ## optional Meta SAM 3 tracker in its own environment (data/engines/sam3); the gated checkpoint is downloaded by hand
	./scripts/setup_sam3.sh

sam3-smoke:       ## real SAM 3 run through DanceVision's runner on the labeled Hiplet clip (needs sam3-setup + make samples)
	$(PY) scripts/sam3_smoke.py

benchmark-trackers: ## SAM 2.1 + Heavy vs SAM 3 + Heavy on labeled group, crossing and solo clips (isolated data folder)
	$(PY) scripts/benchmark_trackers.py --out data/benchmarks/sam3/latest
