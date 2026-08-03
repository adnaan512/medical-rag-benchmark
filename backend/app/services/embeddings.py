"""
Embedding model abstraction.

Supports the three models under benchmark:
  - BAAI/bge-large-en-v1.5   (1024-d, needs an instruction prefix for queries)
  - intfloat/e5-large-v2     (1024-d, needs "query:"/"passage:" prefixes)
  - all-MiniLM-L6-v2         (384-d,  no special prefix)

Each model has different conventions for how queries vs. passages should be
prefixed before encoding; getting this wrong silently degrades retrieval
quality, so it is handled centrally here rather than left to callers.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from sentence_transformers import SentenceTransformer

from app.config import get_settings

TextKind = Literal["query", "passage"]

_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_E5_QUERY_PREFIX = "query: "
_E5_PASSAGE_PREFIX = "passage: "


class EmbeddingModel:
    def __init__(self, model_name: str):
        settings = get_settings()
        self.model_name = model_name
        self.dim = settings.embedding_dims[model_name]
        self._model = SentenceTransformer(model_name, device=settings.embedding_device)

    def _prefix(self, text: str, kind: TextKind) -> str:
        if self.model_name == "BAAI/bge-large-en-v1.5":
            return _BGE_QUERY_PREFIX + text if kind == "query" else text
        if self.model_name == "intfloat/e5-large-v2":
            return (_E5_QUERY_PREFIX if kind == "query" else _E5_PASSAGE_PREFIX) + text
        return text  # all-MiniLM-L6-v2 uses no special prefix

    def encode(self, texts: list[str], kind: TextKind) -> list[list[float]]:
        prefixed = [self._prefix(t, kind) for t in texts]
        vectors = self._model.encode(
            prefixed,
            normalize_embeddings=True,  # cosine similarity via dot product
            show_progress_bar=False,
            batch_size=16,
        )
        return vectors.tolist()

    def encode_one(self, text: str, kind: TextKind) -> list[float]:
        return self.encode([text], kind)[0]


@lru_cache(maxsize=3)
def get_embedding_model(model_name: str) -> EmbeddingModel:
    """Cached so each of the three benchmark models is only loaded once
    per process, even though the user can switch between them at runtime."""
    return EmbeddingModel(model_name)
