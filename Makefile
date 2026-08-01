.PHONY: ingest lint

ingest:
	uv run python -m arag.ingest

lint:
	uv run ruff check --fix . && uv run ruff format .
