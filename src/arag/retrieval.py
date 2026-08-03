"""Hybrid dense+sparse search over the embedded Qdrant index."""

import os
import threading
from functools import lru_cache
from typing import Any

from qdrant_client import QdrantClient, models

from arag.config import settings

_embed_lock = threading.Lock()  # torch model is not thread-safe under parallel workers


def embedder_path(download: bool = False) -> str:
    """Local directory of the embedding model; raises if absent and download is False.

    Loading by repo id would revalidate the snapshot against huggingface.co on every
    start — slow, and impossible offline. Resolving to a path keeps serving local.
    """
    if os.path.isdir(settings.embedding_model):
        return settings.embedding_model
    from huggingface_hub import snapshot_download

    return snapshot_download(
        settings.embedding_model,
        ignore_patterns=["onnx/*", "*.onnx", "imgs/*"],
        local_files_only=not download,
    )


@lru_cache(maxsize=1)
def _embedder():
    from FlagEmbedding import BGEM3FlagModel  # deferred: heavy import

    return BGEM3FlagModel(embedder_path(), normalize_embeddings=True)


@lru_cache(maxsize=1)
def _client() -> QdrantClient:
    return QdrantClient(path=settings.qdrant_path)


@lru_cache(maxsize=1)
def corpus_summary() -> str:
    """Human-readable list of what the index contains, e.g. 'Apple Inc (AAPL) FY2025'."""
    points, _ = _client().scroll(
        settings.qdrant_collection,
        limit=10_000,
        with_payload=["company", "ticker", "fiscal_year", "period_end"],
        with_vectors=False,
    )
    filings = {
        (
            p.payload["company"],
            p.payload["ticker"],
            p.payload["fiscal_year"],
            p.payload["period_end"],
        )
        for p in points
    }
    return "; ".join(f"{c} ({t}) FY{y} ended {e}" for c, t, y, e in sorted(filings))


def hybrid_search(query: str, filters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """RRF fusion of dense and sparse results; returns top rerank_top_n payloads."""
    with _embed_lock:
        out = _embedder().encode([query], return_dense=True, return_sparse=True)
    lexical = out["lexical_weights"][0]
    qfilter = (
        models.Filter(
            must=[
                models.FieldCondition(key=k, match=models.MatchValue(value=v))
                for k, v in filters.items()
            ]
        )
        if filters
        else None
    )
    res = _client().query_points(
        settings.qdrant_collection,
        prefetch=[
            models.Prefetch(
                query=out["dense_vecs"][0].tolist(),
                using="dense",
                limit=settings.retrieval_top_k,
                filter=qfilter,
            ),
            models.Prefetch(
                query=models.SparseVector(
                    indices=[int(t) for t in lexical],
                    values=[float(v) for v in lexical.values()],
                ),
                using="sparse",
                limit=settings.retrieval_top_k,
                filter=qfilter,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=settings.rerank_top_n,
    )
    return [{**p.payload, "score": p.score} for p in res.points]
