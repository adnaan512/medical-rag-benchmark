from __future__ import annotations

from functools import lru_cache

from fastapi import APIRouter, HTTPException

from app.core.rag_pipeline import RagPipeline
from app.models.schemas import QueryRequest, QueryResponse
from app.services.vector_store import VectorStore

router = APIRouter(prefix="/query", tags=["query"])


@lru_cache
def get_pipeline() -> RagPipeline:
    """Lazily initialised so Qdrant doesn't need to be reachable at import time."""
    return RagPipeline()


@lru_cache
def get_store() -> VectorStore:
    """Lazily initialised for the same reason."""
    return VectorStore()


@router.post("", response_model=QueryResponse)
async def query(req: QueryRequest):
    stats = get_store().collection_stats(req.embedding_model)
    if stats["points_count"] == 0:
        raise HTTPException(
            status_code=400,
            detail=(
                f"No documents indexed for embedding model '{req.embedding_model}'. "
                "Upload and ingest at least one PDF with this model selected first."
            ),
        )
    return get_pipeline().query(req.question, req.embedding_model, req.top_k)


@router.get("/collections")
async def list_collections():
    from app.config import get_settings

    settings = get_settings()
    return {
        model: get_store().collection_stats(model)
        for model in settings.embedding_dims.keys()
    }
