.PHONY: ingest ui lint up pull-model eval

eval:
	uv run python -m arag.evaluate

up:
	docker compose up --build -d

pull-model:
	docker compose exec ollama ollama pull gemma4:e4b

ingest:
	uv run python -m arag.ingest

ui:
	uv run streamlit run src/arag/ui.py

lint:
	uv run ruff check --fix . && uv run ruff format .
