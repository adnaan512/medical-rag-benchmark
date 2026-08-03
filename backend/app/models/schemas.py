from typing import Optional

from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    document_id: str
    filename: str
    num_chunks: int
    embedding_model: str
    collection: str


class Citation(BaseModel):
    marker: str  # e.g. "[1]"
    source: str  # filename
    page: int
    chunk_id: str
    text: str
    score: float


class QueryRequest(BaseModel):
    question: str
    embedding_model: str = Field(default="BAAI/bge-large-en-v1.5")
    top_k: int = 5
    collection: Optional[str] = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation]
    embedding_model: str
    retrieval_latency_ms: float
    generation_latency_ms: float


class EvalRequest(BaseModel):
    embedding_models: list[str]
    eval_set_path: str = "./data/sample_eval_set/eval_questions.json"
    top_k: int = 5


class EvalResultRow(BaseModel):
    embedding_model: str
    recall_at_5: float
    faithfulness: float
    answer_correctness: float
    hallucination_rate: float


class EvalResponse(BaseModel):
    results: list[EvalResultRow]
    report_path: str
