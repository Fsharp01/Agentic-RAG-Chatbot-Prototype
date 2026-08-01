"""Hybrid dense+sparse search over the embedded Qdrant index."""

from functools import lru_cache
from typing import Any

from qdrant_client import QdrantClient, models

from arag.config import settings


@lru_cache(maxsize=1)
def _embedder():
    from FlagEmbedding import BGEM3FlagModel  # deferred: heavy import

    return BGEM3FlagModel(settings.embedding_model, normalize_embeddings=True)


@lru_cache(maxsize=1)
def _client() -> QdrantClient:
    return QdrantClient(path=settings.qdrant_path)


def hybrid_search(query: str, filters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """RRF fusion of dense and sparse results; returns top rerank_top_n payloads."""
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
