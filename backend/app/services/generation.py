"""
Answer generation with Qwen 3 8B Instruct.

The model is fixed across every experiment so that the embedding model is
the only independent variable in the benchmark. It is accessed through an
OpenAI-compatible chat completions endpoint (works out of the box with a
local vLLM server, Ollama, or Text Generation Inference), rather than
loading the 8B weights in-process, so the API layer stays lightweight and
the LLM can be swapped for a hosted deployment without code changes.

Start a compatible server with, e.g.:
    vllm serve Qwen/Qwen3-8B-Instruct --port 8001
or
    ollama run qwen3:8b
and point LLM_API_BASE at it (see app/config.py).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from openai import OpenAI

from app.config import get_settings
from app.services.vector_store import RetrievedChunk

SYSTEM_PROMPT = """You are a careful medical research assistant. Answer the \
user's question using ONLY the numbered source passages provided below. \
Every factual claim in your answer must be followed by a citation marker \
like [1] or [2] referencing the passage(s) it is drawn from. If the \
passages do not contain enough information to answer confidently, say so \
explicitly rather than guessing. Do not use outside knowledge."""


@dataclass
class GenerationResult:
    answer: str
    latency_ms: float


def _build_context_block(chunks: list[RetrievedChunk]) -> str:
    lines = []
    for i, c in enumerate(chunks, start=1):
        page_ref = f"p.{c.page_start}" if c.page_start == c.page_end else f"pp.{c.page_start}-{c.page_end}"
        lines.append(f"[{i}] (Source: {c.source}, {page_ref})\n{c.text}")
    return "\n\n".join(lines)


def generate_answer(question: str, chunks: list[RetrievedChunk]) -> GenerationResult:
    settings = get_settings()
    client = OpenAI(base_url=settings.llm_api_base, api_key=settings.llm_api_key)

    context_block = _build_context_block(chunks)
    user_prompt = (
        f"Source passages:\n\n{context_block}\n\n"
        f"Question: {question}\n\n"
        "Answer with inline citation markers [1], [2], etc."
    )

    t0 = time.perf_counter()
    response = client.chat.completions.create(
        model=settings.llm_model_name,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    latency_ms = (time.perf_counter() - t0) * 1000
    answer = response.choices[0].message.content or ""
    return GenerationResult(answer=answer, latency_ms=latency_ms)
