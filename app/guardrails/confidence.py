"""Confidence is computed from observable signals, not taken from the model's self-report (which gets 5%)."""
from app.guardrails.verifier import VerifyOutcome
from app.retrieval.retriever import RetrievalResult
from app.schemas import Confidence, HumanReview, ResponseStatus

W_DENSE, W_MEAT, W_VERIFIER, W_REPAIR, W_SELF = 0.30, 0.30, 0.25, 0.10, 0.05
SELF = {"high": 1.0, "medium": 0.5, "low": 0.0}
SIGN_OFF = "Coder sign-off required before any HCC submission"


def _band(score: float) -> str:
    return "high" if score >= 0.75 else "medium" if score >= 0.5 else "low"


def _meat_signal(outcome: VerifyOutcome) -> float:
    a = outcome.answer
    if a.status == ResponseStatus.guideline_answer or not a.conditions:
        return 1.0 if a.citations else 0.0
    return a.conditions[0].meat.coverage()


def confidence_components(retrieval: RetrievalResult, outcome: VerifyOutcome, repair_attempts: int,
                          self_confidence: str) -> dict[str, dict[str, float]]:
    """The five signals behind the score, each with its weight: one formula for the score and the demo UI."""
    return {
        "retrieval_match": {"value": min(1.0, max(0.0, (retrieval.max_dense - 0.2) / 0.4)), "weight": W_DENSE},
        "meat_coverage": {"value": _meat_signal(outcome), "weight": W_MEAT},
        "verifier_clean": {"value": 0.0 if outcome.violations else 1.0, "weight": W_VERIFIER},
        "no_repair": {"value": 1.0 if repair_attempts == 0 else 0.0, "weight": W_REPAIR},
        "self_rating": {"value": SELF.get(self_confidence, 0.0), "weight": W_SELF},
    }


def score_confidence(retrieval: RetrievalResult, outcome: VerifyOutcome, repair_attempts: int,
                     self_confidence: str) -> Confidence:
    a = outcome.answer
    reasons: list[str] = []
    comp = confidence_components(retrieval, outcome, repair_attempts, self_confidence)
    if comp["retrieval_match"]["value"] < 0.5:  # cosine 0.2 -> 0, 0.6+ -> 1
        reasons.append(f"weak retrieval match (max similarity {retrieval.max_dense:.2f})")
    if a.status == ResponseStatus.guideline_answer or not a.conditions:
        if not a.citations:
            reasons.append("answer has no citations")
    else:
        n = round(comp["meat_coverage"]["value"] * 4)
        reasons.append(f"{n}/4 MEAT elements cited for '{a.conditions[0].condition}'")
    if outcome.violations:
        reasons.append(f"verifier corrected {len(outcome.violations)} issue(s): {', '.join(outcome.violations[:3])}")
    if repair_attempts:
        reasons.append(f"output needed {repair_attempts} repair attempt(s)")

    score = round(sum(v["value"] * v["weight"] for v in comp.values()), 3)
    level = _band(score)
    if outcome.critical:
        level = "low"
        reasons.append("critical grounding violation: confidence capped at low")
    return Confidence(level=level, score=score, reasons=reasons)


def human_review(outcome: VerifyOutcome, confidence: Confidence, tool_records=()) -> HumanReview:
    a = outcome.answer
    reasons: list[str] = []
    if any(c.icd10_code for c in a.conditions):
        reasons.append(SIGN_OFF)
    for t in tool_records:
        if t.status != "ok":  # a failed lookup means the answer is incomplete, never "no review needed"
            reasons.append(f"tool {t.name} failed ({t.status}); verify manually")
    if any(c.status == ResponseStatus.supported and not c.icd10_code for c in a.conditions):
        reasons.append("supported condition has no code from the lookup tool; coder must assign it")
    for flag in outcome.risk_flags:
        reasons.append(f"high-risk pattern flagged: {flag}")
    if confidence.level == "low":
        reasons.append("low confidence")
    if outcome.critical:
        reasons.append("model output contained ungrounded content that was removed")
    if a.status in (ResponseStatus.insufficient_evidence, ResponseStatus.not_codeable_uncertain) and a.conditions:
        reasons.append("consider a provider query before coding")
    reasons = list(dict.fromkeys(reasons))  # a timed-out tool retried with a new term would repeat its reason
    return HumanReview(required=bool(reasons), reasons=reasons)
