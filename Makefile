.PHONY: ingest ui lint

ingest:
	uv run python -m arag.ingest

ui:
	uv run streamlit run src/arag/ui.py

lint:
	uv run ruff check --fix . && uv run ruff format .
