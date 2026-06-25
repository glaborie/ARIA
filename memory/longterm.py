"""
memory/longterm.py
Qdrant-backed long-term memory — persists research summaries across sessions.

Agents call:
    await memory.store(topic, content, metadata)
    results = await memory.recall(query, top_k=5)
"""

from __future__ import annotations

import logging
import os
import uuid
from typing import Any

logger = logging.getLogger(__name__)


class LongTermMemory:
    """
    Semantic memory store backed by Qdrant.
    Embeddings generated via LiteLLM (aria/embed alias).
    """

    def __init__(
        self,
        qdrant_url: str | None = None,
        collection: str | None = None,
        embed_model: str = "aria/embed",
    ) -> None:
        self.qdrant_url  = qdrant_url  or os.getenv("QDRANT_URL", "http://localhost:6333")
        self.collection  = collection  or os.getenv("QDRANT_COLLECTION", "aria_memory")
        self.embed_model = embed_model
        self._client     = None

    async def connect(self) -> None:
        from qdrant_client import AsyncQdrantClient
        from qdrant_client.models import Distance, VectorParams

        api_key = os.getenv("QDRANT_API_KEY") or None
        self._client = AsyncQdrantClient(url=self.qdrant_url, api_key=api_key, timeout=10)

        # Create collection if it doesn't exist (1536 dims for text-embedding-3-small)
        collections = await self._client.get_collections()
        names = [c.name for c in collections.collections]
        if self.collection not in names:
            await self._client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
            )
            logger.info("Created Qdrant collection: %s", self.collection)

    async def store(
        self,
        content: str,
        topic: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Embed content and upsert into the collection. Returns the point ID."""
        assert self._client, "Call connect() first"
        from qdrant_client.models import PointStruct

        vector = await self._embed(content)
        point_id = str(uuid.uuid4())
        payload = {"content": content, "topic": topic, **(metadata or {})}

        await self._client.upsert(
            collection_name=self.collection,
            points=[PointStruct(id=point_id, vector=vector, payload=payload)],
        )
        logger.debug("Stored memory point: %s (topic=%s)", point_id, topic)
        return point_id

    async def recall(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Return the top_k most semantically similar stored memories."""
        assert self._client, "Call connect() first"

        vector = await self._embed(query)
        result = await self._client.query_points(
            collection_name=self.collection,
            query=vector,
            limit=top_k,
            with_payload=True,
        )
        return [
            {"score": h.score, "content": (h.payload or {}).get("content", ""), "metadata": h.payload or {}}
            for h in result.points
        ]

    async def _embed(self, text: str) -> list[float]:
        """Call LiteLLM proxy to generate an embedding vector."""
        try:
            import litellm  # type: ignore[import-untyped]
            resp = await litellm.aembedding(
                model=self.embed_model,
                input=[text],
                api_base=os.getenv("OPENAI_API_BASE", "http://litellm:4000/v1"),
                api_key=os.getenv("OPENAI_API_KEY", "sk-aria-master"),
            )
            return resp.data[0]["embedding"]
        except Exception as exc:
            logger = __import__("logging").getLogger(__name__)
            logger.warning("Embedding failed (%s) — returning zero vector", exc)
            return [0.0] * 1536

    async def close(self) -> None:
        if self._client:
            await self._client.close()
