"""
Maps retrieved chunks (in the order they were passed to the LLM) to
structured Citation objects the frontend can render alongside the answer.
The LLM is prompted to cite passages as [1], [2]... in that same order, so
mapping index -> RetrievedChunk is a direct positional lookup.
"""
from __future__ import annotations

from app.models.schemas import Citation
from app.services.vector_store import RetrievedChunk


def build_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    citations = []
    for i, c in enumerate(chunks, start=1):
        citations.append(
            Citation(
                marker=f"[{i}]",
                source=c.source,
                page=c.page_start,
                chunk_id=c.chunk_id,
                text=c.text,
                score=round(c.score, 4),
            )
        )
    return citations
