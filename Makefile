.PHONY: ingest api ui lint up down logs check pull-model eval

# GPU is used when the nvidia container runtime is there, CPU otherwise — no edits needed
# either way. ARAG_GPU=0 forces CPU, ARAG_GPU=1 forces the overlay on.
ARAG_GPU ?= $(shell docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q nvidia && echo 1 || echo 0)
COMPOSE := docker compose $(if $(filter 1,$(ARAG_GPU)),-f docker-compose.yml -f docker-compose.gpu.yml,)

eval:
	uv run python -m arag.evaluate

loadtest:
	uv run python -m arag.loadtest 60

up:
	@echo "gpu: $(if $(filter 1,$(ARAG_GPU)),yes,no — llm will run on cpu)"
	$(COMPOSE) up --build -d
	$(COMPOSE) logs -f api   # startup checks and model downloads show here

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f api ui

check:
	$(COMPOSE) exec api .venv/bin/python -m arag.preflight

pull-model:
	$(COMPOSE) exec ollama ollama pull gemma4:e4b

ingest:
	uv run python -m arag.ingest

api:
	uv run python -m arag.preflight
	uv run uvicorn arag.api:app --port 8000

ui:
	uv run streamlit run src/arag/ui.py

lint:
	uv run ruff check --fix . && uv run ruff format .
