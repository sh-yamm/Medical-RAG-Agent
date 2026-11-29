"""Wiring: build the index and the pipeline from settings."""
import time

from app.agent.llm_client import NvidiaChatClient
from app.agent.tools import ToolRegistry
from app.config import Settings
from app.ingest.chunker import chunk_document
from app.ingest.loader import load_corpus
from app.ingest.phi import scrub
from app.pipeline import Pipeline
from app.retrieval.embedder import NvidiaEmbedder
from app.retrieval.store import IndexStore
from app.telemetry import TraceLogger


def run_ingest(settings: Settings, embedder=None) -> dict:
    t0 = time.perf_counter()
    embedder = embedder or NvidiaEmbedder(settings)
    docs = load_corpus(settings.corpus_dir)
    phi_found: dict[str, list[str]] = {}
    chunks = []
    for d in docs:
        d.body, found = scrub(d.body)  # scrub BEFORE anything is embedded or sent to an external API
        if found:
            phi_found[d.doc_id] = found
        chunks.extend(chunk_document(d))
    store = IndexStore.build(chunks, embedder, getattr(embedder, "model_used", "unknown"))
    store.save(settings.index_dir)
    return {"documents": len(docs), "chunks": len(chunks), "phi_redacted": phi_found,
            "embed_model": store.embed_model, "index_dir": str(settings.index_dir),
            "latency_ms": int((time.perf_counter() - t0) * 1000)}


def build_pipeline(settings: Settings, embedder=None, client=None) -> Pipeline:
    store = IndexStore.load(settings.index_dir)  # raises FileNotFoundError when not ingested yet
    if embedder is None:
        embedder = NvidiaEmbedder(settings)
        if store.embed_model in (settings.embed_model, settings.embed_fallback_model):
            embedder.model_used = store.embed_model  # query vectors must live in the index's space
        embedder.pinned = True
    return Pipeline(settings, store, embedder, client or NvidiaChatClient(settings),
                    ToolRegistry(settings.data_dir, settings.tool_timeout_s, settings.fault_tool_timeout),
                    TraceLogger(settings.logs_dir))
