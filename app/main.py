"""FastAPI service. Run: uvicorn app.main:app  (or: python cli.py serve)"""
from typing import Callable

from fastapi import FastAPI, HTTPException

from app.config import get_settings
from app.factory import build_pipeline, run_ingest
from app.pipeline import Pipeline
from app.retrieval.embedder import EmbeddingUnavailable
from app.schemas import QueryRequest, QueryResponse

NO_INDEX = "Index not built. POST /ingest or run `python cli.py ingest`."


def create_app(pipeline_factory: Callable[[], Pipeline] | None = None) -> FastAPI:
    app = FastAPI(title="MEAT Evidence Assistant", version="1.0",
                  description="Grounded HCC/MEAT chart-review answers with citations, tool-sourced codes and guardrails. "
                              "Synthetic data only.")
    factory = pipeline_factory or (lambda: build_pipeline(get_settings()))
    state: dict = {"pipeline": None}

    def pipeline() -> Pipeline:
        if state["pipeline"] is None:
            try:
                state["pipeline"] = factory()
            except FileNotFoundError:
                raise HTTPException(status_code=503, detail=NO_INDEX)
        return state["pipeline"]

    @app.get("/health")
    def health() -> dict:
        try:
            pipeline()
            loaded = True
        except HTTPException:
            loaded = False
        return {"status": "ok", "index_loaded": loaded}

    @app.post("/ingest")
    def ingest() -> dict:
        summary = run_ingest(get_settings())
        state["pipeline"] = None  # reload with the fresh index on next query
        return summary

    @app.post("/query", response_model=QueryResponse)
    def query(req: QueryRequest) -> QueryResponse:
        try:
            return pipeline().query(req)
        except EmbeddingUnavailable as e:
            raise HTTPException(status_code=503, detail=f"Embedding service unavailable, retry later ({e})")

    return app


app = create_app()
