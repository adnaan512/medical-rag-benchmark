from __future__ import annotations

from fastapi import APIRouter

from app.models.schemas import EvalRequest, EvalResponse, EvalResultRow

router = APIRouter(prefix="/evaluate", tags=["evaluate"])


@router.post("", response_model=EvalResponse)
async def run_evaluation(req: EvalRequest):
    # Imported lazily: RAGAS + its dependency tree are heavy and only
    # needed for this endpoint, not for normal ingest/query traffic.
    from evaluation.ragas_eval import evaluate_embedding_models

    results = evaluate_embedding_models(
        embedding_models=req.embedding_models,
        eval_set_path=req.eval_set_path,
        top_k=req.top_k,
    )
    rows = [EvalResultRow(**r) for r in results["rows"]]
    return EvalResponse(results=rows, report_path=results["report_path"])
