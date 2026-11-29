import json

import pytest

from app.agent.tools import ToolRegistry
from app.config import Settings
from app.ingest.chunker import chunk_document
from app.ingest.loader import load_corpus
from app.ingest.phi import scrub
from app.pipeline import Pipeline
from app.retrieval.store import IndexStore
from app.schemas import QueryRequest, QueryResponse
from app.telemetry import TraceLogger, estimate_cost
from app.agent.llm_client import Usage
from tests.fakes import FAKE_TAU, FakeEmbedder, ScriptedChatClient, reply, tool_call


@pytest.fixture(scope="module")
def store():
    s = Settings(_env_file=None)
    chunks = []
    for d in load_corpus(s.corpus_dir):
        d.body = scrub(d.body)[0]
        chunks += chunk_document(d)
    return IndexStore.build(chunks, FakeEmbedder())


def make(store, script, tmp_path):
    s = Settings(_env_file=None, gate_tau=FAKE_TAU, logs_dir=tmp_path)
    client = ScriptedChatClient(script)
    p = Pipeline(s, store, FakeEmbedder(), client, ToolRegistry(s.data_dir), TraceLogger(tmp_path))
    return p, client


def chf_answer(label):
    return json.dumps({
        "status": "supported", "answer": f"Chronic systolic CHF is assessed and treated [{label}].",
        "conditions": [{"condition": "Chronic systolic heart failure", "status": "supported", "icd10_code": "I50.22",
                        "hcc_v28": "HCC 226 (mock)",
                        "meat": {"monitor": [], "evaluate": [label], "assess": [label], "treat": [label]},
                        "evidence_quotes": [{"citation": label, "quote": "Continue furosemide 40 mg daily"}]}],
        "citations": [label], "missing_information": [], "self_confidence": "high"})


def test_refusal_no_llm_call(store, tmp_path):
    p, client = make(store, [], tmp_path)
    r = p.query(QueryRequest(query="Is CHF supported for P-999?"))
    assert r.status.value == "refused" and not r.meta.llm_called and client.calls == []
    assert any("P-999" in m for m in r.missing_information)
    assert not r.human_review.required


def test_supported_end_to_end(store, tmp_path):
    p, _ = make(store, [], tmp_path)
    ap = next(sc.label for sc in p.retrieve_only(QueryRequest(query="Is chronic systolic heart failure supported for P-102?")).chunks
              if sc.chunk.chunk_id == "P-102#assessment-and-plan-0")
    p.client = ScriptedChatClient([reply(tool_calls=[tool_call("lookup_icd10_hcc", '{"term": "chronic systolic heart failure"}')]),
                                   reply(chf_answer(ap))])
    r = p.query(QueryRequest(query="Is chronic systolic heart failure supported for P-102?"))
    QueryResponse.model_validate(r.model_dump())
    assert r.status.value == "supported"
    assert r.conditions[0].icd10_code == "I50.22"
    assert r.citations[0].chunk_id == "P-102#assessment-and-plan-0"
    assert r.human_review.required and r.meta.llm_called and r.meta.tokens_in == 200
    assert p.last_raw is not None and p.last_raw.status.value == "supported"


def test_error_fallback_when_unparseable(store, tmp_path):
    p, _ = make(store, [reply("garbage"), reply("garbage"), reply("garbage")], tmp_path)
    r = p.query(QueryRequest(query="Is CHF supported for P-102?"))
    assert r.status.value == "error_fallback" and r.human_review.required
    assert r.meta.repair_attempts == 2


def test_trace_written(store, tmp_path):
    p, _ = make(store, [], tmp_path)
    p.query(QueryRequest(query="Is CHF supported for P-999? Patient: Jordan Mock"))
    lines = (tmp_path / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and "Jordan Mock" not in lines[0]
    assert json.loads(lines[0])["status"] == "refused"


def test_estimate_cost():
    pricing = {"m": (1.0, 2.0)}
    assert estimate_cost("m", Usage(1_000_000, 500_000, 0), pricing) == pytest.approx(2.0)
    assert estimate_cost("unknown", Usage(10, 10, 0), pricing) == 0.0


def test_unparseable_without_reasoning_escalates_once_with_reasoning(store, tmp_path):
    p, _ = make(store, [], tmp_path)
    p.s = p.s.model_copy(update={"llm_reasoning": False})
    q = QueryRequest(query="Is chronic systolic heart failure supported for P-102?")
    ap = next(sc.label for sc in p.retrieve_only(q).chunks if sc.chunk.chunk_id == "P-102#assessment-and-plan-0")
    p.client = ScriptedChatClient([reply("not json"), reply("still not json"), reply("nope"),  # reasoning off: 1 + 2 repairs
                                   reply(chf_answer(ap))])                                   # escalated run
    r = p.query(q)
    assert r.status.value == "supported" and r.meta.escalated
    assert p.client.calls[3]["reasoning"] is True and all(c["reasoning"] is False for c in p.client.calls[:3])
    assert r.meta.tokens_in == 400 and r.meta.repair_attempts == 2   # usage of both runs is counted
    assert r.meta.parse_errors and all(len(e) <= 200 for e in r.meta.parse_errors)


def test_unparseable_with_reasoning_does_not_escalate(store, tmp_path):
    p, _ = make(store, [reply("x"), reply("y"), reply("z")], tmp_path)
    r = p.query(QueryRequest(query="Is chronic systolic heart failure supported for P-102?"))
    assert r.status.value == "error_fallback" and not r.meta.escalated and len(p.client.calls) == 3
    assert r.meta.parse_errors


def test_unexpected_error_becomes_error_fallback_with_trace(store, tmp_path):
    p, _ = make(store, [ValueError("provider returned something odd")], tmp_path)
    r = p.query(QueryRequest(query="Is chronic systolic heart failure supported for P-102?"))
    assert r.status.value == "error_fallback" and r.human_review.required
    assert "internal_error" in r.verifier.violations
    assert (tmp_path / "traces.jsonl").read_text(encoding="utf-8").count("internal_error") == 1


def test_refusal_names_patient_and_dos(store, tmp_path):
    p, client = make(store, [], tmp_path)
    from datetime import date
    r = p.query(QueryRequest(query="Is CHF supported for P-102?", patient_id="P-102", dos=date(2020, 1, 1)))
    assert r.status.value == "refused" and client.calls == []
    assert any("P-102" in m and "2020-01-01" in m for m in r.missing_information)
