FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

COPY src ./src
COPY data ./data
COPY .streamlit ./.streamlit
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev

# bake the embedder into the image: no network needed on first query
RUN .venv/bin/python -c "from huggingface_hub import snapshot_download; \
    snapshot_download('BAAI/bge-m3', ignore_patterns=['onnx/*', '*.onnx', 'imgs/*'])"

EXPOSE 8501
CMD [".venv/bin/streamlit", "run", "src/arag/ui.py", \
     "--server.port=8501", "--server.address=0.0.0.0"]
