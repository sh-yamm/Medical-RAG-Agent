"""End-to-end query pipeline: retrieve -> Gate 1 -> agent -> parse/repair -> verify -> confidence -> response."""
import time
import uuid

from app.agent.llm_client import ChatClient, Usage
from app.agent.loop import AgentResult, format_context, run_agent
from app.agent.tools import ToolRegistry
from app.config import Settings
from app.guardrails.confidence import confidence_components, human_review, score_confidence
from app.guardrails.verifier import verify
from app.prompts import load_prompt
from app.retrieval.retriever import RetrievalResult, retrieve
from app.retrieval.store import IndexStore
from app.schemas import (ChunkTrace, Citation, Confidence, GateTrace, HumanReview, LLMAnswer, Meta, PipelineTrace,
                         QueryRequest, QueryResponse, ResponseStatus, VerifierReport)
from app.telemetry import TraceLogger, estimate_cost

GATE_MESSAGES = {
    "patient_required": "patient_id (question is about a patient record but no patient was given)",
    "low_similarity": "No corpus content relevant to the question",
    "empty_retrieval": "No corpus content relevant to the question",
}


class Pipeline:
    def __init__(self, settings: Settings, store: IndexStore, embedder, client: ChatClient, tools: ToolRegistry,
                 logger: TraceLogger | None = None):
        self.s, self.store, self.embedder, self.client, self.tools, self.logger = settings, store, embedder, client, tools, logger
        self.last_raw: LLMAnswer | None = None

    def retrieve_only(self, req: QueryRequest) -> RetrievalResult:
        return retrieve(self.store, self.embedder, req.query, req.patient_id, req.dos, self.s)

    def variant(self, reasoning: bool | None = None, fault_malformed: bool = False,
                fault_tool_timeout: bool = False) -> "Pipeline":
        """A per-request copy with overrides (demo UI). Shares the index, embedder, chat client and logger;
        never mutates this pipeline, so an override cannot leak into the next request."""
        update = {"fault_malformed_json": fault_malformed, "fault_tool_timeout": fault_tool_timeout}
        if reasoning is not None:
            update["llm_reasoning"] = reasoning
        s = self.s.model_copy(update=update)
        tools = ToolRegistry(s.data_dir, s.tool_timeout_s, True) if fault_tool_timeout else self.tools
        return Pipeline(s, self.store, self.embedder, self.client, tools, self.logger)

    def query(self, req: QueryRequest) -> QueryResponse:
        return self.run(req)[0]

    def run(self, req: QueryRequest) -> tuple[QueryResponse, PipelineTrace]:
        """Answer one question and return the stage-by-stage trace alongside (used by the demo UI)."""
        t0 = time.perf_counter()
        extra: dict = {"dropped": [], "raw": None, "components": {}}
        trace_id = uuid.uuid4().hex[:12]
        self.last_raw = None
        r = self.retrieve_only(req)
        meta = Meta(trace_id=trace_id, prompt_version=req.prompt_version, latency_ms={"retrieve": r.latency_ms})

        if not r.gate_passed:
            resp = self._refusal(r, meta)
        else:
            try:
                context, dropped = format_context(r.chunks, self.s.max_context_tokens)
                extra["dropped"] = dropped
                agent = self._run_agent(context, req)
                self._fill_meta(meta, agent)
                if agent.answer is None:
                    resp = self._fallback(agent, meta)
                else:
                    self.last_raw = extra["raw"] = agent.answer
                    resp = self._grounded(r, agent, meta, req, dropped, extra)
            except Exception as e:  # anything unforeseen still yields a structured answer and a trace line
                meta.llm_called = True
                resp = self._fallback(AgentResult(error="internal_error", parse_errors=[type(e).__name__]), meta)
        resp.meta.latency_ms["total"] = int((time.perf_counter() - t0) * 1000)
        if self.logger:
            self.logger.write({"trace_id": trace_id, "query": req.query, "patient_id": r.patient_id,
                               "status": resp.status.value, "gate_reason": r.gate_reason,
                               "confidence": resp.confidence.level, "flags": resp.risk_flags,
                               "violations": resp.verifier.violations,
                               "tools": [(t.name, t.status, t.invoked_by) for t in resp.tool_calls],
                               **resp.meta.model_dump(exclude={"trace_id"})})
        return resp, self._trace(r, extra, req)

    def _trace(self, r: RetrievalResult, extra: dict, req: QueryRequest) -> PipelineTrace:
        gate = GateTrace(passed=r.gate_passed, reason=r.gate_reason, patient_id=r.patient_id,
                         best_similarity=round(r.max_dense, 4), threshold=self.s.gate_tau, allowed_chunks=r.allowed)
        chunks = [ChunkTrace(label=sc.label, chunk_id=sc.chunk.chunk_id, doc_id=sc.chunk.doc_id,
                             doc_type=sc.chunk.doc_type, patient_id=sc.chunk.patient_id, dos=sc.chunk.dos,
                             encounter_type=sc.chunk.encounter_type, section=sc.chunk.section, text=sc.chunk.text,
                             dense=round(sc.dense, 4), bm25=round(sc.bm25, 3), rrf=round(sc.rrf, 5))
                  for sc in (r.chunks if r.gate_passed else [])]
        settings = {"prompt_version": req.prompt_version, "reasoning": self.s.llm_reasoning,
                    "fault_malformed": self.s.fault_malformed_json, "fault_tool_timeout": self.tools.fault_timeout}
        return PipelineTrace(gate=gate, chunks=chunks, context_dropped=extra["dropped"], raw_answer=extra["raw"],
                             confidence_components=extra["components"], settings=settings)

    # ------------------------------------------------------------------
    def _run_agent(self, context: str, req: QueryRequest) -> AgentResult:
        prompt = load_prompt(self.s.prompts_dir, req.prompt_version)
        agent = run_agent(self.client, self.tools, prompt, context, req.query, self.s,
                          fault_malformed=self.s.fault_malformed_json)
        if agent.error == "output_unparseable" and not self.s.llm_reasoning:
            # thinking-off is the cheap default; escalate once to thinking-on rather than give up
            second = run_agent(self.client, self.tools, prompt, context, req.query,
                               self.s.model_copy(update={"llm_reasoning": True}), fault_malformed=self.s.fault_malformed_json)
            second.usage = agent.usage + second.usage
            second.repair_attempts += agent.repair_attempts
            second.parse_errors = agent.parse_errors + second.parse_errors
            second.tool_records = agent.tool_records + second.tool_records
            second.latency_ms += agent.latency_ms
            second.escalated = True
            agent = second
        return agent

    def _fill_meta(self, meta: Meta, agent: AgentResult) -> None:
        u: Usage = agent.usage
        meta.llm_called = True
        meta.model, meta.fallback_used, meta.repair_attempts = agent.model, agent.fallback_used, agent.repair_attempts
        meta.tokens_in, meta.tokens_out, meta.reasoning_tokens = u.prompt_tokens, u.completion_tokens, u.reasoning_tokens
        meta.est_cost_usd = estimate_cost(agent.model, u, self.s.pricing)
        meta.latency_ms["agent"] = agent.latency_ms
        meta.escalated, meta.parse_errors = agent.escalated, agent.parse_errors

    def _refusal(self, r: RetrievalResult, meta: Meta) -> QueryResponse:
        if r.gate_reason == "unknown_patient":
            missing = [f"No documents for patient {r.patient_id}"]
        elif r.gate_reason == "no_note_for_dos":
            missing = [f"No note for patient {r.patient_id} on date of service {r.dos}"]
        else:
            missing = [GATE_MESSAGES.get(r.gate_reason or "", "Insufficient context")]
        reason = f"refused before any LLM call: {r.gate_reason}"
        if r.gate_reason == "low_similarity":
            reason += f" (max similarity {r.max_dense:.2f} < threshold {self.s.gate_tau:.2f})"
        return QueryResponse(
            status=ResponseStatus.refused,
            answer="The ingested documents do not contain enough information to answer this question.",
            verifier=VerifierReport(passed=True), confidence=Confidence(level="low", score=0.0, reasons=[reason]),
            missing_information=missing, human_review=HumanReview(required=False), meta=meta)

    def _fallback(self, agent: AgentResult, meta: Meta) -> QueryResponse:
        why = {"output_unparseable": "model output could not be parsed after repairs",
               "internal_error": "unexpected internal error (see trace)"}.get(
            agent.error or "", "language model unavailable after retries and fallback")
        return QueryResponse(
            status=ResponseStatus.error_fallback, answer=f"No validated answer: {why}.",
            tool_calls=agent.tool_records, verifier=VerifierReport(passed=False, violations=[agent.error or "error"]),
            confidence=Confidence(level="low", score=0.0, reasons=[why]),
            missing_information=["A validated model answer"],
            human_review=HumanReview(required=True, reasons=[f"automated answer failed: {agent.error}"]), meta=meta)

    def _grounded(self, r: RetrievalResult, agent: AgentResult, meta: Meta, req: QueryRequest,
                  dropped: list[str], extra: dict | None = None) -> QueryResponse:
        t0 = time.perf_counter()
        outcome = verify(agent.answer, r, agent.tool_records, self.tools, r.patient_id)
        meta.latency_ms["verify"] = int((time.perf_counter() - t0) * 1000)
        a = outcome.answer
        conf = score_confidence(r, outcome, agent.repair_attempts, a.self_confidence)
        if extra is not None:
            extra["components"] = confidence_components(r, outcome, agent.repair_attempts, a.self_confidence)
        labels = r.by_label()
        quotes = {q.citation: q.quote for c in a.conditions for q in c.evidence_quotes}
        ids = list(dict.fromkeys([*a.citations, *[i for c in a.conditions for i in c.meat.cited()]]))
        citations = [Citation(id=i, chunk_id=labels[i].chunk.chunk_id, doc_id=labels[i].chunk.doc_id,
                              quote=quotes.get(i, labels[i].chunk.text[:160])) for i in ids if i in labels]
        missing = list(a.missing_information)
        if dropped:
            missing.append(f"context budget dropped lower-ranked chunks: {', '.join(dropped)}")
        return QueryResponse(
            status=a.status, answer=a.answer, conditions=a.conditions, citations=citations,
            tool_calls=[*agent.tool_records, *outcome.extra_tool_records], risk_flags=outcome.risk_flags,
            verifier=VerifierReport(passed=not outcome.violations, violations=outcome.violations),
            confidence=conf, missing_information=missing, human_review=human_review(outcome, conf, [*agent.tool_records, *outcome.extra_tool_records]), meta=meta)
