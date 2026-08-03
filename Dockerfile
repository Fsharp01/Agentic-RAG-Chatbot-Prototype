# Backend: agent graph, retrieval, embedded Qdrant index.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app
# HF_HOME is a volume at runtime: the embedder downloads once on first start
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 HF_HOME=/models/hf

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev --extra api

COPY src ./src
COPY data/raw ./data/raw
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --extra api

# ingest at build: the corpus ships, the index is derived. The embedder is pulled
# for this step and dropped in the same layer, so it never reaches the image.
RUN .venv/bin/python -m arag.ingest && rm -rf /models/hf

EXPOSE 8000
CMD ["sh", "-c", ".venv/bin/python -m arag.preflight; \
     exec .venv/bin/uvicorn arag.api:app --host 0.0.0.0 --port 8000"]
