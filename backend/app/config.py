"""
Central configuration for the Medical RAG system.
All values can be overridden via environment variables / .env file.
"""
from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


EmbeddingModelName = Literal[
    "BAAI/bge-large-en-v1.5",
    "intfloat/e5-large-v2",
    "all-MiniLM-L6-v2",
]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- Qdrant ---
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    collection_prefix: str = "medrag"

    # --- Chunking ---
    chunk_size_tokens: int = 512
    chunk_overlap_tokens: int = 50

    # --- Embeddings ---
    default_embedding_model: EmbeddingModelName = "BAAI/bge-large-en-v1.5"
    embedding_device: str = "cpu"  # "cuda" if a GPU is available

    embedding_dims: dict[str, int] = {
        "BAAI/bge-large-en-v1.5": 1024,
        "intfloat/e5-large-v2": 1024,
        "all-MiniLM-L6-v2": 384,
    }

    # --- LLM (Qwen 3 8B Instruct served via an OpenAI-compatible endpoint,
    #     e.g. vLLM: `vllm serve Qwen/Qwen3-8B-Instruct --port 8001`
    #     or Ollama: `ollama run qwen3:8b`) ---
    llm_api_base: str = "http://localhost:8001/v1"
    llm_api_key: str = "not-needed"
    llm_model_name: str = "Qwen/Qwen3-8B-Instruct"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1024

    # --- Retrieval ---
    default_top_k: int = 5

    # --- Storage ---
    upload_dir: str = "./data/uploads"


@lru_cache
def get_settings() -> Settings:
    return Settings()
