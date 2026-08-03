import sys
from pathlib import Path

# Add the project root (one level above backend/) to sys.path so that
# `from evaluation.ragas_eval import ...` works inside routes_eval.py
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import routes_eval, routes_ingest, routes_query


app = FastAPI(
    title="Medical Literature RAG API",
    description=(
        "Retrieval-Augmented Generation system for medical literature "
        "(PubMed PDFs), supporting citation-aware Q&A and embedding-model "
        "benchmarking via RAGAS."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(routes_ingest.router)
app.include_router(routes_query.router)
app.include_router(routes_eval.router)


@app.get("/health")
async def health():
    return {"status": "ok"}
