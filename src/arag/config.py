from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ARAG_", env_file=".env", extra="ignore")

    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "gemma4:e4b"
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024

    qdrant_path: str = "data/qdrant"
    qdrant_collection: str = "filings"

    chunk_size: int = 1500
    chunk_overlap: int = 200
    retrieval_top_k: int = 20
    rerank_top_n: int = 6

    max_rewrites: int = 2
    max_replans: int = 1
    max_subtasks: int = 6
    request_timeout_s: float = 180.0

    # startup checks (see preflight.py); ARAG_UI_PORT is read by docker compose, not here
    auto_pull: bool = False
    preflight_timeout_s: float = 90.0


settings = Settings()
