"""Routes for the localhost demo UI (web/). The real API (POST /query) is untouched: these return the same
QueryResponse plus a stage-by-stage trace, and apply per-request overrides to a copy of the pipeline."""
from datetime import datetime, timezone
from typing import Callable, Literal

import yaml
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.config import Settings
from app.demo_metrics import eval_metrics, session_metrics
from app.pipeline import Pipeline
from app.retrieval.embedder import EmbeddingUnavailable
from app.schemas import PipelineTrace, QueryRequest, QueryResponse

STARTED = datetime.now(timezone.utc)


class DemoRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    prompt_version: Literal["v1", "v2"] = "v2"
    reasoning: bool = True
    fault_malformed: bool = False
    fault_tool_timeout: bool = False


class DemoResponse(BaseModel):
    response: QueryResponse
    trace: PipelineTrace


def make_demo_router(get_pipeline: Callable[[], Pipeline], settings: Settings) -> APIRouter:
    router = APIRouter(prefix="/demo", tags=["demo UI"])

    @router.post("/query", response_model=DemoResponse)
    def demo_query(req: DemoRequest) -> DemoResponse:
        pipe = get_pipeline().variant(reasoning=req.reasoning, fault_malformed=req.fault_malformed,
                                      fault_tool_timeout=req.fault_tool_timeout)
        try:
            resp, trace = pipe.run(QueryRequest(query=req.query, prompt_version=req.prompt_version))
        except EmbeddingUnavailable as e:
            raise HTTPException(status_code=503, detail=f"Embedding service unavailable, retry later ({e})")
        return DemoResponse(response=resp, trace=trace)

    @router.get("/cases")
    def demo_cases() -> list[dict]:
        path = settings.root / "eval" / "cases.yaml"
        if not path.exists():
            return []
        return [{"id": c["id"], "query": c["query"]} for c in yaml.safe_load(path.read_text(encoding="utf-8"))]

    @router.get("/metrics")
    def demo_metrics() -> dict:
        log = settings.logs_dir / "traces.jsonl"
        return {"session": {"all": session_metrics(log), "since_start": session_metrics(log, since=STARTED)},
                "eval": eval_metrics(settings.root / "eval")}

    return router
