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
