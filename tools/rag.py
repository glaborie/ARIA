"""
tools/rag.py
Qdrant-backed RAG: ingestion + retrieval.

Embeddings via LiteLLM proxy (aria/embed → text-embedding-3-small).
Falls back to zero-vectors when no embed model is reachable (dev/test).
"""
from __future__ import annotations

import logging
import os
import uuid
from typing import Any

logger = logging.getLogger(__name__)

_QDRANT_URL  = lambda: os.getenv("QDRANT_URL",       "http://localhost:6333")
_COLLECTION  = lambda: os.getenv("QDRANT_COLLECTION", "aria_memory")
_EMBED_MODEL = "aria/embed"
_VECTOR_SIZE = 1536   # text-embedding-3-small


async def _get_client():
    from qdrant_client import AsyncQdrantClient
    api_key = os.getenv("QDRANT_API_KEY") or None
    return AsyncQdrantClient(url=_QDRANT_URL(), api_key=api_key, timeout=10)


async def _ensure_collection(client, collection: str) -> None:
    from qdrant_client.models import Distance, VectorParams
    existing = {c.name for c in (await client.get_collections()).collections}
    if collection not in existing:
        await client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=_VECTOR_SIZE, distance=Distance.COSINE),
        )
        logger.info("Created Qdrant collection: %s", collection)


async def _embed(text: str) -> list[float]:
    """Embed text via LiteLLM proxy. Falls back to zero vector on error."""
    try:
        import litellm  # type: ignore[import-untyped]
        resp = await litellm.aembedding(
            model=_EMBED_MODEL,
            input=[text],
            api_base=os.getenv("OPENAI_API_BASE", "http://litellm:4000/v1"),
            api_key=os.getenv("OPENAI_API_KEY",   "sk-aria-master"),
        )
        return resp.data[0]["embedding"]
    except Exception as exc:
        logger.warning("Embedding failed (%s) — using zero vector", exc)
        return [0.0] * _VECTOR_SIZE


# ── Public API ────────────────────────────────────────────────────────────────

async def ingest(
    content: str,
    source: str = "",
    topic: str = "",
    collection: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> str:
    """
    Chunk, embed, and upsert content into Qdrant.
    Returns the point_id of the stored document.
    Simple single-chunk strategy for Phase 2 — chunking added in Phase 5.
    """
    coll   = collection or _COLLECTION()
    client = await _get_client()
    await _ensure_collection(client, coll)

    from qdrant_client.models import PointStruct
    vector   = await _embed(content)
    point_id = str(uuid.uuid4())
    payload  = {
        "content":  content,
        "source":   source,
        "topic":    topic,
        **(metadata or {}),
    }
    await client.upsert(
        collection_name=coll,
        points=[PointStruct(id=point_id, vector=vector, payload=payload)],
    )
    await client.close()
    logger.debug("Ingested point %s into %s", point_id, coll)
    return point_id


async def retrieve(
    query: str,
    collection: str | None = None,
    top_k: int = 5,
    score_threshold: float = 0.6,
) -> dict[str, Any]:
    """
    Semantic search in Qdrant. Returns matching passages above score_threshold.

    Returns:
        {
            "passages": [{"text", "source", "score", "metadata"}, ...],
            "collection": str,
        }
    """
    coll   = collection or _COLLECTION()
    client = await _get_client()
    await _ensure_collection(client, coll)

    from qdrant_client.models import ScoredPoint
    vector = await _embed(query)
    result = await client.query_points(
        collection_name=coll,
        query=vector,
        limit=top_k,
        score_threshold=score_threshold,
        with_payload=True,
    )
    await client.close()

    hits: list[ScoredPoint] = result.points
    passages = [
        {
            "text":     (h.payload or {}).get("content", ""),
            "source":   (h.payload or {}).get("source",  ""),
            "score":    round(h.score, 4),
            "metadata": {k: v for k, v in (h.payload or {}).items() if k not in ("content", "source")},
        }
        for h in hits
    ]
    return {"passages": passages, "collection": coll}
