from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.core.rag_pipeline import RagPipeline
from app.models.schemas import QueryRequest, QueryResponse
from app.services.vector_store import VectorStore

router = APIRouter(prefix="/query", tags=["query"])
pipeline = RagPipeline()
_store = VectorStore()


@router.post("", response_model=QueryResponse)
async def query(req: QueryRequest):
    stats = _store.collection_stats(req.embedding_model)
    if stats["points_count"] == 0:
        raise HTTPException(
            status_code=400,
            detail=(
                f"No documents indexed for embedding model '{req.embedding_model}'. "
                "Upload and ingest at least one PDF with this model selected first."
            ),
        )
    return pipeline.query(req.question, req.embedding_model, req.top_k)


@router.get("/collections")
async def list_collections():
    from app.config import get_settings

    settings = get_settings()
    return {
        model: _store.collection_stats(model)
        for model in settings.embedding_dims.keys()
    }
