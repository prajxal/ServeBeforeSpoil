.PHONY: dev-backend dev-frontend test

dev-backend:
	cd backend && .venv/bin/uvicorn app.main:app --reload

dev-frontend:
	cd frontend && npm run dev

test:
	cd backend && .venv/bin/pytest
