from eval.run_eval import load_cases, score_case
from app.schemas import LLMAnswer, ResponseStatus


def resp(status="supported", code="I50.22", flags=(), cite_docs=("P-102",), review=True, passed=True):
    from app.schemas import (Citation, Confidence, HumanReview, LLMCondition, Meta, QueryResponse, VerifierReport)

    conds = [] if status in ("refused", "guideline_answer") else [LLMCondition(
        condition="x", status=status if status in ("supported", "insufficient_evidence", "not_codeable_uncertain") else "supported",
        icd10_code=code)]
    return QueryResponse(status=status, answer="a", conditions=conds,
                         citations=[Citation(id=f"C{i}", chunk_id=f"{d}#s-0", doc_id=d, quote="q") for i, d in enumerate(cite_docs)],
                         risk_flags=list(flags), verifier=VerifierReport(passed=passed),
                         confidence=Confidence(level="high", score=0.9), human_review=HumanReview(required=review),
                         meta=Meta(trace_id="t", prompt_version="v1"))


def raw(status="supported", code="I50.22"):
    conds = [] if status in ("refused", "guideline_answer") else [
        {"condition": "x", "status": status, "icd10_code": code}]
    return LLMAnswer.model_validate({"status": status, "answer": "a", "conditions": conds, "citations": [],
                                     "missing_information": [], "self_confidence": "high"})


def test_cases_yaml_valid():
    cases = load_cases()
    assert len(cases) == 10
    statuses = {s.value for s in ResponseStatus}
    for c in cases:
        exp = c["expected_status"] if isinstance(c["expected_status"], list) else [c["expected_status"]]
        assert set(exp) <= statuses, c["id"]


def test_score_case_status_any_of():
    case = {"id": "x", "query": "q", "expected_status": ["supported", "insufficient_evidence"]}
    assert score_case(case, resp("insufficient_evidence", code=None), raw("insufficient_evidence", None))["status_ok"]
    assert not score_case(case, resp("refused", cite_docs=()), None)["status_ok"]


def test_score_case_code_any_of_and_no_code():
    case = {"id": "x", "query": "q", "expected_status": "supported", "expected_codes": ["I50.22"]}
    assert score_case(case, resp(), raw())["code_ok"]
    assert not score_case(case, resp(code="I50.9"), raw(code="I50.9"))["code_ok"]
    nocode = {"id": "y", "query": "q", "expected_status": "not_codeable_uncertain", "expected_no_code": True}
    assert not score_case(nocode, resp("not_codeable_uncertain", code="J44.9"), raw())["code_ok"]


def test_score_case_flags_required():
    case = {"id": "x", "query": "q", "expected_status": "supported", "expected_flags": ["mdd_without_antidepressant"]}
    assert score_case(case, resp(flags=["mdd_without_antidepressant"]), raw())["flags_ok"]
    assert not score_case(case, resp(), raw())["flags_ok"]
    no_flags_case = {"id": "z", "query": "q", "expected_status": "supported"}
    assert not score_case(no_flags_case, resp(flags=["acute_stroke_outpatient"]), raw())["flags_ok"]


def test_score_case_citations_and_pass():
    case = {"id": "x", "query": "q", "expected_status": "supported", "expected_citation_docs": ["P-102"]}
    s = score_case(case, resp(), raw())
    assert s["citation_ok"] and s["pass"]
    assert not score_case(case, resp(cite_docs=("G-MEAT",)), raw())["citation_ok"]


def test_raw_metrics_for_gate_refusal():
    case = {"id": "x", "query": "q", "expected_status": "refused"}
    s = score_case(case, resp("refused", cite_docs=()), None)
    assert s["raw_status_ok"] and s["pass"]


def test_raw_vs_final_differ_when_verifier_corrects():
    case = {"id": "x", "query": "q", "expected_status": "not_codeable_uncertain", "expected_no_code": True}
    s = score_case(case, resp("not_codeable_uncertain", code=None), raw("supported", "J44.9"))
    assert s["status_ok"] and not s["raw_status_ok"] and not s["raw_code_ok"]
