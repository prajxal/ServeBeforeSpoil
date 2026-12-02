.PHONY: setup data dev-backend dev-frontend test results up down

setup:
	python3 -m venv backend/.venv
	backend/.venv/bin/pip install -r backend/requirements-dev.txt
	cd frontend && npm ci

data:
	cd backend && .venv/bin/python data/raw/fetch_data.py --verify-only
	cd backend && .venv/bin/python -m app.engine.cleaning
	cd backend && .venv/bin/python -m app.engine.evaluation --out data/clean/evaluation.json

dev-backend:
	cd backend && .venv/bin/uvicorn app.main:app --reload

dev-frontend:
	cd frontend && npm run dev

test:
	cd backend && .venv/bin/pytest
	cd frontend && npm test && npm run build

results:
	cd backend && .venv/bin/python ../docs/results/generate_results.py

up:
	docker compose up --build

down:
	docker compose down
