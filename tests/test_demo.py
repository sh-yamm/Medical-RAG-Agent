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


# ---------------- Task 2: /demo router and metrics ----------------
import json  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402

from app.demo_metrics import eval_metrics, session_metrics  # noqa: E402
from app.main import create_app  # noqa: E402


@pytest.fixture
def demo_client(store, tmp_path):
    p, _ = make(store, [], tmp_path)
    return TestClient(create_app(pipeline_factory=lambda: p, settings=p.s)), p


def test_demo_query_returns_response_and_trace(demo_client):
    c, p = demo_client
    p.client = ScriptedChatClient(supported_script(p))
    r = c.post("/demo/query", json={"query": Q})
    assert r.status_code == 200
    body = r.json()
    assert body["response"]["status"] == "supported"
    assert [x["label"] for x in body["trace"]["chunks"]] == ["C1", "C2", "C3", "C4", "C5", "C6"]
    assert body["trace"]["raw_answer"]["conditions"][0]["icd10_code"] == "I50.22"


def test_demo_overrides_do_not_leak(demo_client):
    c, p = demo_client
    r1 = c.post("/demo/query", json={"query": "Is CHF supported for P-999?", "reasoning": False,
                                     "fault_malformed": True, "fault_tool_timeout": True, "prompt_version": "v1"})
    s1 = r1.json()["trace"]["settings"]
    assert s1 == {"prompt_version": "v1", "reasoning": False, "fault_malformed": True, "fault_tool_timeout": True}
    assert p.s.llm_reasoning is True and p.s.fault_malformed_json is False and not p.tools.fault_timeout
    s2 = c.post("/demo/query", json={"query": "Is CHF supported for P-999?"}).json()["trace"]["settings"]
    assert s2 == {"prompt_version": "v2", "reasoning": True, "fault_malformed": False, "fault_tool_timeout": False}


def test_demo_query_validation_and_no_index(demo_client):
    c, _ = demo_client
    assert c.post("/demo/query", json={"query": ""}).status_code == 422
    assert c.post("/demo/query", json={"query": "x", "prompt_version": "v3"}).status_code == 422

    def no_index():
        raise FileNotFoundError("no index")
    c2 = TestClient(create_app(pipeline_factory=no_index))
    r = c2.post("/demo/query", json={"query": "Is CHF supported for P-102?"})
    assert r.status_code == 503 and "ingest" in r.json()["detail"]


def test_demo_cases_lists_eval_questions(demo_client):
    c, _ = demo_client
    cases = c.get("/demo/cases").json()
    assert len(cases) == 10 and cases[0]["id"].startswith("e01") and "P-101" in cases[0]["query"]


def test_demo_metrics_endpoint_shape(demo_client):
    c, _ = demo_client
    m = c.get("/demo/metrics").json()
    assert set(m) == {"session", "eval"} and set(m["session"]) == {"all", "since_start"}
    assert any(run["prompt"] == "v2" for run in m["eval"]["runs"]) and m["eval"]["v1"]["pass_rate"] == 0.5


def test_root_serves_page_and_query_unchanged(demo_client):
    c, _ = demo_client
    r = c.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    q = c.post("/query", json={"query": "Is CHF supported for P-999?"}).json()
    assert "trace" not in q and q["status"] == "refused"


def _line(ts, **kw):
    base = {"trace_id": "t", "query": "q", "status": "supported", "violations": [], "llm_called": True,
            "latency_ms": {"agent": 1000, "total": 1010}, "tokens_in": 100, "tokens_out": 50, "reasoning_tokens": 10,
            "est_cost_usd": 0.001, "fallback_used": False, "repair_attempts": 0, "ts": ts}
    base.update(kw)
    return json.dumps(base)


def test_session_metrics_counts_and_medians(tmp_path):
    log = tmp_path / "traces.jsonl"
    log.write_text("\n".join([
        _line("2026-12-01T10:00:00+00:00", latency_ms={"agent": 1000}),
        _line("2026-12-03T10:00:00+00:00", latency_ms={"agent": 3000}, violations=["code_not_from_tool:E11.9"],
              repair_attempts=1),
        _line("2026-12-03T11:00:00+00:00", status="refused", llm_called=False, latency_ms={"total": 1},
              tokens_in=0, tokens_out=0, reasoning_tokens=0, est_cost_usd=0.0),
        _line("2026-12-03T12:00:00+00:00", status="error_fallback"),
        "not json",
    ]), encoding="utf-8")
    m = session_metrics(log)
    assert m["questions"] == 4 and m["refused"] == 1 and m["fallbacks"] == 1 and m["llm_answers"] == 3
    assert m["verifier_corrected"] == 1 and m["repairs"] == 1
    assert m["ai_ms_median"] == 1000 and m["total_cost_usd"] == pytest.approx(0.003)
    assert m["status_counts"]["supported"] == 2
    recent = session_metrics(log, since=datetime(2026, 12, 3, tzinfo=timezone.utc))
    assert recent["questions"] == 3


def test_session_metrics_missing_file_is_zero(tmp_path):
    m = session_metrics(tmp_path / "nope.jsonl")
    assert m["questions"] == 0 and m["ai_ms_median"] == 0 and m["total_cost_usd"] == 0


def test_eval_metrics_reads_runs_and_v1(tmp_path):
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "v2_reasoning-off_run1.json").write_text(
        json.dumps({"summary": {"pass_rate": 1.0, "est_cost_usd": 0.012}, "rows": []}), encoding="utf-8")
    (tmp_path / "results_v1.md").write_text(
        "# x\n\n## Summary\n\n| metric | value |\n|---|---|\n| pass_rate | 50% |\n| repairs | 12 |\n", encoding="utf-8")
    m = eval_metrics(tmp_path)
    assert m["runs"] == [{"name": "v2_reasoning-off_run1", "prompt": "v2", "reasoning": "off", "run": 1,
                          "summary": {"pass_rate": 1.0, "est_cost_usd": 0.012}}]
    assert m["v1"] == {"pass_rate": 0.5, "repairs": 12}
    assert eval_metrics(tmp_path / "missing") == {"runs": [], "v1": {}}
