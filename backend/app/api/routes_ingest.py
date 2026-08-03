from __future__ import annotations

import os
import shutil
import uuid
from functools import lru_cache

from fastapi import APIRouter, File, HTTPException, UploadFile, Form

from app.config import get_settings
from app.core.rag_pipeline import RagPipeline
from app.models.schemas import IngestResponse

router = APIRouter(prefix="/ingest", tags=["ingest"])


@lru_cache
def get_pipeline() -> RagPipeline:
    """Lazily initialised so Qdrant doesn't need to be reachable at import time."""
    return RagPipeline()


@router.post("", response_model=IngestResponse)
async def ingest_pdf(
    file: UploadFile = File(...),
    embedding_model: str = Form(default="BAAI/bge-large-en-v1.5"),
):
    if file.content_type != "application/pdf" and not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    settings = get_settings()
    os.makedirs(settings.upload_dir, exist_ok=True)
    tmp_path = os.path.join(settings.upload_dir, f"{uuid.uuid4()}_{file.filename}")

    with open(tmp_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = get_pipeline().ingest(tmp_path, filename=file.filename, embedding_model=embedding_model)
    except KeyError:
        raise HTTPException(status_code=400, detail=f"Unsupported embedding model: {embedding_model}")
    finally:
        # Always clean up the temp file — prevents disk bloat on repeated uploads
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return result
