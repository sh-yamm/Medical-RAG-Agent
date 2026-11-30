from app.guardrails.confidence import human_review, score_confidence
from app.guardrails.verifier import VerifyOutcome
from app.retrieval.retriever import RetrievalResult
from app.schemas import LLMAnswer


def ans(status="supported", meat=None, code="I50.22"):
    meat = meat or {"monitor": ["C1"], "evaluate": ["C1"], "assess": ["C1"], "treat": ["C1"]}
    return LLMAnswer.model_validate({
        "status": status, "answer": "x [C1]", "citations": ["C1"], "missing_information": [], "self_confidence": "high",
        "conditions": [{"condition": "CHF", "status": status if status != "guideline_answer" else "supported",
                        "icd10_code": code, "hcc_v28": None, "meat": meat, "evidence_quotes": []}]})


def outcome(a, violations=(), flags=(), critical=False):
    return VerifyOutcome(a, list(flags), list(violations), [], critical)


R_HIGH = RetrievalResult(max_dense=0.7, gate_passed=True)


def test_confidence_bands():
    high = score_confidence(R_HIGH, outcome(ans()), 0, "high")
    assert high.level == "high" and high.score >= 0.75
    thin = ans(meat={"monitor": [], "evaluate": [], "assess": ["C1"], "treat": []})
    low = score_confidence(RetrievalResult(max_dense=0.3), outcome(thin, violations=["quote_not_found:C1"]), 2, "low")
    assert low.level == "low" and low.score < 0.5 and low.reasons


def test_critical_forces_low():
    c = score_confidence(R_HIGH, outcome(ans(), violations=["code_not_from_tool:I50.22"], critical=True), 0, "high")
    assert c.level == "low"


def test_human_review_required_when_coded():
    o = outcome(ans())
    hr = human_review(o, score_confidence(R_HIGH, o, 0, "high"))
    assert hr.required and hr.reasons[0] == "Coder sign-off required before any HCC submission"


def test_human_review_flags_listed():
    o = outcome(ans(code=None), flags=["acute_stroke_outpatient"])
    hr = human_review(o, score_confidence(R_HIGH, o, 0, "high"))
    assert hr.required and any("acute_stroke_outpatient" in r for r in hr.reasons)


def test_review_required_when_tool_failed():
    # live demo: the ICD lookup timed out, the condition stayed "supported" with no code, and review said "not required"
    from app.schemas import ToolCallRecord
    o = outcome(ans(code=None))
    failed = [ToolCallRecord(name="lookup_icd10_hcc", args={"term": "CHF"}, status="timeout", invoked_by="model",
                             latency_ms=6000, result={"error": "timeout"})]
    hr = human_review(o, score_confidence(R_HIGH, o, 0, "high"), failed * 2)  # timeout + retry with a new term
    assert hr.required and sum("lookup_icd10_hcc" in r and "timeout" in r for r in hr.reasons) == 1


def test_review_required_when_supported_condition_has_no_code():
    o = outcome(ans(code=None))
    hr = human_review(o, score_confidence(R_HIGH, o, 0, "high"))
    assert hr.required and any("no code" in r for r in hr.reasons)


def test_guideline_answer_no_review():
    a = LLMAnswer.model_validate({"status": "guideline_answer", "answer": "MEAT is... [C1]", "citations": ["C1"],
                                  "conditions": [], "missing_information": [], "self_confidence": "high"})
    o = outcome(a)
    c = score_confidence(R_HIGH, o, 0, "high")
    assert c.level == "high" and not human_review(o, c).required
