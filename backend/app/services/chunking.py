"""
Token-based text chunking with configurable window size and overlap.

Chunk boundaries are computed on a token stream (tiktoken cl100k_base is
used as a model-agnostic proxy tokenizer -- it gives stable, reproducible
token counts across all three embedding models we benchmark, none of which
ship a mutually compatible tokenizer of their own). Each chunk retains the
source filename and the page number(s) it was drawn from so citations can
point back to an exact page.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import tiktoken

from app.services.pdf_extraction import PageText

_ENCODER = tiktoken.get_encoding("cl100k_base")


@dataclass
class Chunk:
    chunk_id: str
    source: str
    page_start: int
    page_end: int
    text: str
    token_count: int
    metadata: dict = field(default_factory=dict)


def _tokenize_with_page_map(pages: list[PageText]) -> tuple[list[int], list[int]]:
    """Flatten all pages into one token stream, remembering the source page
    of every token so a chunk that straddles a page boundary can report an
    accurate [page_start, page_end] range."""
    tokens: list[int] = []
    token_pages: list[int] = []
    for page in pages:
        page_tokens = _ENCODER.encode(page.text)
        tokens.extend(page_tokens)
        token_pages.extend([page.page_number] * len(page_tokens))
        # small separator between pages so words from different pages don't fuse
        sep = _ENCODER.encode("\n\n")
        tokens.extend(sep)
        token_pages.extend([page.page_number] * len(sep))
    return tokens, token_pages


def chunk_document(
    pages: list[PageText],
    source: str,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
) -> list[Chunk]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    tokens, token_pages = _tokenize_with_page_map(pages)
    chunks: list[Chunk] = []

    step = chunk_size - chunk_overlap
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        window_tokens = tokens[start:end]
        window_pages = token_pages[start:end]
        text = _ENCODER.decode(window_tokens).strip()

        if text:
            chunks.append(
                Chunk(
                    chunk_id=str(uuid.uuid4()),
                    source=source,
                    page_start=min(window_pages),
                    page_end=max(window_pages),
                    text=text,
                    token_count=len(window_tokens),
                    metadata={"source": source},
                )
            )

        if end == len(tokens):
            break
        start += step

    return chunks
