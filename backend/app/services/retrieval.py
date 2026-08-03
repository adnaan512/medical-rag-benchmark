from __future__ import annotations

import time
from dataclasses import dataclass

from app.services.embeddings import get_embedding_model
from app.services.vector_store import RetrievedChunk, VectorStore


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    latency_ms: float


def retrieve(question: str, embedding_model: str, top_k: int, store: VectorStore) -> RetrievalResult:
    model = get_embedding_model(embedding_model)
    t0 = time.perf_counter()
    query_vector = model.encode_one(question, kind="query")
    chunks = store.search(embedding_model, query_vector, top_k=top_k)
    latency_ms = (time.perf_counter() - t0) * 1000
    return RetrievalResult(chunks=chunks, latency_ms=latency_ms)
