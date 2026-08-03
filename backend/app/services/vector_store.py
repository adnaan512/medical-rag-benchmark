"""
Thin wrapper around the Qdrant client.

Design choice: each embedding model gets its OWN collection
(`{prefix}_{model_slug}`) rather than sharing one collection, because the
three benchmark models have different vector dimensionalities (1024, 1024,
384) and mixing them in a single collection is not meaningful for
similarity search. This also makes benchmarking clean: re-indexing with a
different embedding model never overwrites another model's index, so all
three can be compared side by side without re-ingesting documents.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.config import get_settings
from app.services.chunking import Chunk


def collection_name_for(embedding_model: str) -> str:
    settings = get_settings()
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", embedding_model).strip("_").lower()
    return f"{settings.collection_prefix}_{slug}"


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    source: str
    page_start: int
    page_end: int
    score: float


class VectorStore:
    def __init__(self):
        settings = get_settings()
        self._url = settings.qdrant_url
        self._api_key = settings.qdrant_api_key
        self.client = QdrantClient(url=self._url, api_key=self._api_key)

    def _reconnect(self) -> None:
        """Recreate the client if Qdrant restarted (stale lru_cache connection)."""
        try:
            self.client.get_collections()          # lightweight ping
        except Exception:
            self.client = QdrantClient(url=self._url, api_key=self._api_key)

    def ensure_collection(self, embedding_model: str, dim: int) -> str:
        self._reconnect()
        name = collection_name_for(embedding_model)
        existing = {c.name for c in self.client.get_collections().collections}
        if name not in existing:
            self.client.create_collection(
                collection_name=name,
                vectors_config=qmodels.VectorParams(size=dim, distance=qmodels.Distance.COSINE),
            )
        return name

    def upsert_chunks(
        self,
        embedding_model: str,
        chunks: list[Chunk],
        vectors: list[list[float]],
        document_id: str,
    ) -> None:
        name = collection_name_for(embedding_model)
        points = [
            qmodels.PointStruct(
                id=chunk.chunk_id,
                vector=vector,
                payload={
                    "text": chunk.text,
                    "source": chunk.source,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "document_id": document_id,
                    "token_count": chunk.token_count,
                },
            )
            for chunk, vector in zip(chunks, vectors)
        ]
        self.client.upsert(collection_name=name, points=points)

    def search(
        self, embedding_model: str, query_vector: list[float], top_k: int = 5
    ) -> list[RetrievedChunk]:
        name = collection_name_for(embedding_model)
        hits = self.client.search(collection_name=name, query_vector=query_vector, limit=top_k)
        return [
            RetrievedChunk(
                chunk_id=str(h.id),
                text=h.payload["text"],
                source=h.payload["source"],
                page_start=h.payload["page_start"],
                page_end=h.payload["page_end"],
                score=h.score,
            )
            for h in hits
        ]

    def collection_stats(self, embedding_model: str) -> dict:
        name = collection_name_for(embedding_model)
        try:
            info = self.client.get_collection(name)
            return {"collection": name, "points_count": info.points_count}
        except Exception:
            return {"collection": name, "points_count": 0}
