"""Demo UI support: pipeline trace, per-request variants, the /demo router and metrics."""
import pytest

from app.agent.tools import ToolRegistry
from app.config import Settings
from app.ingest.chunker import chunk_document
from app.ingest.loader import load_corpus
from app.ingest.phi import scrub
from app.pipeline import Pipeline
from app.retrieval.store import IndexStore
from app.schemas import QueryRequest
from app.telemetry import TraceLogger
from tests.fakes import FAKE_TAU, FakeEmbedder, ScriptedChatClient, reply, tool_call
from tests.test_pipeline import chf_answer

Q = "Is chronic systolic heart failure supported for P-102?"


@pytest.fixture(scope="module")
def store():
    s = Settings(_env_file=None)
    chunks = []
    for d in load_corpus(s.corpus_dir):
        d.body = scrub(d.body)[0]
        chunks += chunk_document(d)
    return IndexStore.build(chunks, FakeEmbedder())


def make(store, script, tmp_path, **over):
    s = Settings(_env_file=None, gate_tau=FAKE_TAU, logs_dir=tmp_path, **over)
    client = ScriptedChatClient(script)
    return Pipeline(s, store, FakeEmbedder(), client, ToolRegistry(s.data_dir), TraceLogger(tmp_path)), client


def supported_script(p):
    ap = next(sc.label for sc in p.retrieve_only(QueryRequest(query=Q)).chunks
              if sc.chunk.chunk_id == "P-102#assessment-and-plan-0")
    return [reply(tool_calls=[tool_call("lookup_icd10_hcc", '{"term": "chronic systolic heart failure"}')]),
            reply(chf_answer(ap))]


# ---------------- Task 1: trace and variants ----------------
def test_run_returns_trace_for_supported_answer(store, tmp_path):
    p, _ = make(store, [], tmp_path)
    p.client = ScriptedChatClient(supported_script(p))
    resp, trace = p.run(QueryRequest(query=Q))
    assert resp.status.value == "supported"
    assert trace.gate.passed and trace.gate.patient_id == "P-102" and trace.gate.reason is None
    assert trace.gate.threshold == FAKE_TAU and trace.gate.allowed_chunks == 19
    assert [c.label for c in trace.chunks] == ["C1", "C2", "C3", "C4", "C5", "C6"]
    assert all(c.rrf > 0 for c in trace.chunks) and any(c.bm25 > 0 for c in trace.chunks)
    assert all(c.text for c in trace.chunks)
    assert trace.raw_answer is not None and trace.raw_answer.conditions[0].icd10_code == "I50.22"
    total = sum(v["value"] * v["weight"] for v in trace.confidence_components.values())
    assert round(total, 3) == resp.confidence.score
    assert trace.settings["prompt_version"] == "v2" and trace.settings["reasoning"] is True


def test_query_still_returns_response_only(store, tmp_path):
    p, _ = make(store, [], tmp_path)
    p.client = ScriptedChatClient(supported_script(p))
    r = p.query(QueryRequest(query=Q))
    assert r.status.value == "supported"


def test_trace_for_refusal_has_gate_only(store, tmp_path):
    p, client = make(store, [], tmp_path)
    resp, trace = p.run(QueryRequest(query="Is CHF supported for P-999?"))
    assert resp.status.value == "refused" and client.calls == []
    assert not trace.gate.passed and trace.gate.reason == "unknown_patient"
    assert trace.chunks == [] and trace.raw_answer is None


def test_raw_answer_kept_before_verifier_changes(store, tmp_path):
    import json
    p, _ = make(store, [], tmp_path)
    # a code the tool never returned: the verifier removes it, the raw answer keeps it
    bad = json.loads(chf_answer("C1"))
    bad["conditions"][0]["icd10_code"] = "E11.9"
    p.client = ScriptedChatClient([reply(json.dumps(bad))])
    resp, trace = p.run(QueryRequest(query=Q))
    assert trace.raw_answer.conditions[0].icd10_code == "E11.9"
    assert resp.conditions[0].icd10_code is None


def test_variant_overrides_one_request_only(store, tmp_path):
    p, client = make(store, [], tmp_path)
    v = p.variant(reasoning=False, fault_malformed=True, fault_tool_timeout=True)
    assert v is not p and v.s.llm_reasoning is False and v.s.fault_malformed_json is True and v.tools.fault_timeout
    assert p.s.llm_reasoning is True and p.s.fault_malformed_json is False and not p.tools.fault_timeout
    assert v.store is p.store and v.client is p.client and v.logger is p.logger


def test_variant_reasoning_reaches_chat_client(store, tmp_path):
    p, _ = make(store, [], tmp_path)
    p.client = ScriptedChatClient(supported_script(p))
    v = p.variant(reasoning=False, fault_malformed=False, fault_tool_timeout=False)
    resp, trace = v.run(QueryRequest(query=Q))
    assert resp.status.value == "supported" and trace.settings["reasoning"] is False
    assert p.client.calls and all(c["reasoning"] is False for c in p.client.calls)


def test_confidence_components_match_score():
    from app.guardrails.confidence import confidence_components, score_confidence
    from app.guardrails.verifier import VerifyOutcome
    from app.retrieval.retriever import RetrievalResult
    from app.schemas import LLMAnswer

    a = LLMAnswer.model_validate({"status": "guideline_answer", "answer": "x [C1]", "conditions": [],
                                  "citations": ["C1"], "missing_information": [], "self_confidence": "medium"})
    r = RetrievalResult(max_dense=0.4)
    out = VerifyOutcome(answer=a)
    comp = confidence_components(r, out, 1, "medium")
    assert set(comp) == {"retrieval_match", "meat_coverage", "verifier_clean", "no_repair", "self_rating"}
    assert round(sum(v["value"] * v["weight"] for v in comp.values()), 3) == score_confidence(r, out, 1, "medium").score
