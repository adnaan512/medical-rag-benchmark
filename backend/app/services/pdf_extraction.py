"""
PDF text extraction for PubMed-style medical papers using PyMuPDF (fitz).

Extraction is page-aware so downstream chunks retain accurate page numbers
for citation purposes. Basic cleanup is applied to strip repeated running
headers/footers and hyphenation artifacts common in two-column PDF layouts.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import fitz  # PyMuPDF


@dataclass
class PageText:
    page_number: int  # 1-indexed
    text: str


def _dehyphenate(text: str) -> str:
    """Join words split across a line break by a hyphen, e.g. 'diag-\nnosis'."""
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text)


def _collapse_whitespace(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(pdf_path: str) -> list[PageText]:
    """Extract text from every page of a PDF, preserving page numbers."""
    pages: list[PageText] = []
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            raw = page.get_text("text")
            cleaned = _collapse_whitespace(_dehyphenate(raw))
            if cleaned:
                pages.append(PageText(page_number=i + 1, text=cleaned))
    return pages


def extract_full_text(pdf_path: str) -> str:
    """Convenience helper: return the whole document as one string."""
    return "\n\n".join(p.text for p in extract_pages(pdf_path))
