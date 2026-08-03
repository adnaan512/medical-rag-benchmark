from __future__ import annotations

import uuid

from app.config import get_settings
from app.models.schemas import Citation, IngestResponse, QueryResponse
from app.services.chunking import chunk_document
from app.services.citation import build_citations
from app.services.embeddings import get_embedding_model
from app.services.generation import generate_answer
from app.services.pdf_extraction import extract_pages
from app.services.retrieval import retrieve
from app.services.vector_store import VectorStore, collection_name_for


class RagPipeline:
    """High-level façade used by both the FastAPI routes and the
    evaluation scripts, so ingestion/query logic is defined exactly once."""

    def __init__(self):
        self.settings = get_settings()
        self.store = VectorStore()

    def ingest(self, pdf_path: str, filename: str, embedding_model: str) -> IngestResponse:
        pages = extract_pages(pdf_path)
        chunks = chunk_document(
            pages,
            source=filename,
            chunk_size=self.settings.chunk_size_tokens,
            chunk_overlap=self.settings.chunk_overlap_tokens,
        )

        model = get_embedding_model(embedding_model)
        self.store.ensure_collection(embedding_model, model.dim)

        passages = [c.text for c in chunks]
        vectors = model.encode(passages, kind="passage")

        document_id = str(uuid.uuid4())
        self.store.upsert_chunks(embedding_model, chunks, vectors, document_id)

        return IngestResponse(
            document_id=document_id,
            filename=filename,
            num_chunks=len(chunks),
            embedding_model=embedding_model,
            collection=collection_name_for(embedding_model),
        )

    def query(self, question: str, embedding_model: str, top_k: int) -> QueryResponse:
        retrieval = retrieve(question, embedding_model, top_k, self.store)
        generation = generate_answer(question, retrieval.chunks)
        citations: list[Citation] = build_citations(retrieval.chunks)

        return QueryResponse(
            question=question,
            answer=generation.answer,
            citations=citations,
            embedding_model=embedding_model,
            retrieval_latency_ms=round(retrieval.latency_ms, 2),
            generation_latency_ms=round(generation.latency_ms, 2),
        )
