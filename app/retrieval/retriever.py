"""Hybrid retrieval (dense + BM25, fused with Reciprocal Rank Fusion), patient/DOS scoping, and Gate 1.

Gate 1 runs BEFORE any LLM call: if retrieval cannot support an answer, the pipeline refuses at zero LLM cost
and with zero chance of a hallucinated answer."""
import re
import time
from dataclasses import dataclass, field

import numpy as np

from app.config import Settings
from app.retrieval.bm25 import expand_query, tokenize
from app.retrieval.store import IndexStore
from app.schemas import Chunk

_PATIENT = re.compile(r"\bP-\d{3}\b", re.IGNORECASE)


@dataclass
class ScoredChunk:
    chunk: Chunk
    dense: float
    rrf: float
    label: str = ""
    bm25: float = 0.0  # keyword score (shown by the demo UI)


@dataclass
class RetrievalResult:
    chunks: list[ScoredChunk] = field(default_factory=list)
    max_dense: float = 0.0
    gate_passed: bool = False
    gate_reason: str | None = None
    patient_id: str | None = None
    dos: str | None = None
    is_guideline_query: bool = False
    latency_ms: int = 0
    allowed: int = 0  # chunks eligible after the patient filter

    def by_label(self) -> dict[str, ScoredChunk]:
        return {sc.label: sc for sc in self.chunks}


def resolve_patient(query: str, explicit: str | None) -> str | None:
    if explicit:
        return explicit
    m = _PATIENT.search(query)
    return m.group(0).upper() if m else None


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: -kv[1])


def retrieve(store: IndexStore, embedder, query: str, patient_id: str | None, dos, settings: Settings) -> RetrievalResult:
    t0 = time.perf_counter()
    pid = resolve_patient(query, patient_id)
    dos_s = str(dos) if dos else None
    res = RetrievalResult(patient_id=pid, dos=dos_s)

    if pid and not any(c.patient_id == pid for c in store.chunks):
        res.gate_reason = "unknown_patient"
        return _done(res, t0)
    if pid and dos_s and not any(c.patient_id == pid and c.dos == dos_s for c in store.chunks):
        res.gate_reason = "no_note_for_dos"  # guideline chunks alone must never stand in for the patient's note
        return _done(res, t0)

    def eligible(c: Chunk) -> bool:
        if c.doc_type == "guideline":
            return True
        return pid is not None and c.patient_id == pid and (dos_s is None or c.dos == dos_s)

    cand = [i for i, c in enumerate(store.chunks) if eligible(c)]
    res.allowed = len(cand)
    if not cand:
        res.gate_reason = "empty_retrieval"
        return _done(res, t0)

    qv = embedder.embed([expand_query(query)], "query")
    dense_all, ids = store.index.search(qv, len(store.chunks))
    dense = {int(i): float(s) for i, s in zip(ids[0], dense_all[0]) if i >= 0}
    bm25 = store.bm25.scores(tokenize(query))

    dense_rank = sorted(cand, key=lambda i: -dense.get(i, -1.0))[: settings.top_k_dense]
    bm25_rank = [i for i in sorted(cand, key=lambda i: -bm25[i]) if bm25[i] > 0][: settings.top_k_dense]
    fused = rrf([[str(i) for i in dense_rank], [str(i) for i in bm25_rank]], k=settings.rrf_k)[: settings.top_k_final]

    res.chunks = [ScoredChunk(store.chunks[int(i)], dense.get(int(i), 0.0), s, f"C{n}", float(bm25[int(i)]))
                  for n, (i, s) in enumerate(fused, start=1)]
    res.max_dense = max((sc.dense for sc in res.chunks), default=0.0)

    if not res.chunks:
        res.gate_reason = "empty_retrieval"
    elif pid is None and max(dense.values(), default=0.0) < settings.gate_tau:
        res.gate_reason = "low_similarity"  # nothing in the whole corpus is about this: off-corpus question
    elif pid is None:
        # Decide on the UNFILTERED corpus: if chart-note chunks outrank guidelines, the question is about a
        # patient's record, and answering it without knowing which patient would mix records.
        all_ids = list(range(len(store.chunks)))
        g_dense = sorted(all_ids, key=lambda i: -dense.get(i, -1.0))[: settings.top_k_dense]
        g_bm25 = [i for i in sorted(all_ids, key=lambda i: -bm25[i]) if bm25[i] > 0][: settings.top_k_dense]
        top3 = [int(i) for i, _ in rrf([[str(i) for i in g_dense], [str(i) for i in g_bm25]], k=settings.rrf_k)[:3]]
        res.is_guideline_query = sum(store.chunks[i].doc_type == "guideline" for i in top3) >= 2
        if not res.is_guideline_query:
            res.gate_reason = "patient_required"
    if res.gate_reason is None and res.max_dense < settings.gate_tau:
        res.gate_reason = "low_similarity"
    res.gate_passed = res.gate_reason is None
    return _done(res, t0)


def _done(res: RetrievalResult, t0: float) -> RetrievalResult:
    res.latency_ms = int((time.perf_counter() - t0) * 1000)
    if res.gate_reason:
        res.gate_passed = False
    return res
