"""Deterministic grounding verifier: the "rules check" half of "LLM proposes, rules verify".

Runs after schema validation and never trusts the model's word for anything checkable:
citations must point at retrieved chunks, quotes must exist in them, codes must have come from the lookup
tool in THIS request, guideline text never counts as patient evidence, outpatient uncertain diagnoses are not
codeable, and two audit-known high-risk patterns are flagged (with the medication check run by code, not by
model choice)."""
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from app.agent.tools import ToolRegistry, codes_returned
from app.retrieval.bm25 import tokenize
from app.retrieval.retriever import RetrievalResult
from app.schemas import ConditionStatus, LLMAnswer, ResponseStatus, ToolCallRecord

_CITE_GROUP = re.compile(r"\[([^\[\]]+)\]")
_CITE_ID = re.compile(r"\bC\d+\b")
_ICD_IN_TEXT = re.compile(r"\b[A-TV-Z]\d{2}(?:\.[0-9A-Z]{1,4})?\b")
UNCERTAIN = re.compile(r"(?<![a-z])(r/o|rule out|probable|probably|suspected|suspect|possible|possibly|questionable|"
                       r"likely|working diagnosis|consistent with|compatible with)(?![a-z])", re.I)
ACUTE_STROKE = re.compile(r"\bacute\s+(stroke|cva|infarct|cerebral infarction|ischemic stroke)\b", re.I)
STROKE_WORDS = re.compile(r"stroke|cva|cerebral infarction|cerebrovascular", re.I)
GENERIC = {"chronic", "disease", "disorder", "type", "unspecified", "with", "without", "the", "and", "of", "acute",
           "rule", "out", "r/o", "history", "stage"}
CRITICAL_PREFIXES = ("unknown_citation", "code_not_from_tool", "code_in_text_not_from_tool")


@dataclass
class VerifyOutcome:
    answer: LLMAnswer
    risk_flags: list[str] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    extra_tool_records: list[ToolCallRecord] = field(default_factory=list)
    critical: bool = False


def extract_citation_ids(text: str) -> list[str]:
    out = []
    for group in _CITE_GROUP.findall(text or ""):
        out.extend(_CITE_ID.findall(group))
    return out


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9%./ ]", " ", s.lower())).strip()


def _quote_in(quote: str, text: str) -> bool:
    q, t = _norm(quote).replace(" ", ""), _norm(text).replace(" ", "")
    if not q:
        return False
    if q in t:
        return True
    n = len(q)
    step = max(1, n // 10)
    return any(SequenceMatcher(None, q, t[i:i + n]).ratio() >= 0.9 for i in range(0, max(1, len(t) - n + 1), step))


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.;\n])\s*|\n", text) if s.strip()]


def _key_tokens(condition: str) -> set[str]:
    return {t for t in tokenize(condition) if t not in GENERIC and len(t) > 2}


def verify(answer: LLMAnswer, retrieval: RetrievalResult, tool_records: list[ToolCallRecord],
           tools: ToolRegistry, patient_id: str | None) -> VerifyOutcome:
    a = answer.model_copy(deep=True)
    out = VerifyOutcome(answer=a)
    labels = retrieval.by_label()
    tool_codes = codes_returned(tool_records)
    code_hcc = {m["icd10"]: m["hcc_v28"] for r in tool_records if r.name == "lookup_icd10_hcc" and r.status == "ok"
                for m in r.result.get("matches", [])}

    # 1. citations must reference retrieved chunks
    cited = set(extract_citation_ids(a.answer)) | set(a.citations)
    for c in a.conditions:
        cited |= set(c.meat.cited()) | {q.citation for q in c.evidence_quotes}
    for bad in sorted(cited - set(labels)):
        out.violations.append(f"unknown_citation:{bad}")
    valid = lambda ids: [i for i in ids if i in labels]  # noqa: E731
    a.citations = valid(a.citations)
    for c in a.conditions:
        c.meat.monitor, c.meat.evaluate = valid(c.meat.monitor), valid(c.meat.evaluate)
        c.meat.assess, c.meat.treat = valid(c.meat.assess), valid(c.meat.treat)
        kept = []
        for q in c.evidence_quotes:
            if q.citation not in labels:
                continue
            # 2. quotes must exist in the chunk they cite
            if _quote_in(q.quote, labels[q.citation].chunk.text):
                kept.append(q)
            else:
                out.violations.append(f"quote_not_found:{q.citation}")
        c.evidence_quotes = kept

    # 3. codes only from the lookup tool (structured fields and free text)
    for c in a.conditions:
        if c.icd10_code and c.icd10_code not in tool_codes:
            out.violations.append(f"code_not_from_tool:{c.icd10_code}")
            c.icd10_code, c.hcc_v28 = None, None
        elif c.icd10_code:
            c.hcc_v28 = code_hcc.get(c.icd10_code)  # HCC always taken from the table, never from the model
    for code in sorted(set(_ICD_IN_TEXT.findall(a.answer))):
        if code not in tool_codes:
            out.violations.append(f"code_in_text_not_from_tool:{code}")

    if a.status == ResponseStatus.guideline_answer:
        if any(c.icd10_code for c in a.conditions):
            out.violations.append("codes_in_guideline_answer")
        for c in a.conditions:
            c.icd10_code, c.hcc_v28 = None, None
    else:
        for c in a.conditions:
            own = [labels[i].chunk for i in set(c.meat.cited()) | {q.citation for q in c.evidence_quotes}
                   if labels[i].chunk.doc_type == "chart_note" and labels[i].chunk.patient_id == patient_id]
            # 4. supported requires MEAT evidence from THIS patient's note (guidelines never count)
            if c.status == ConditionStatus.supported and not own:
                out.violations.append(f"no_patient_meat_evidence:{c.condition}")
                c.status = ConditionStatus.insufficient_evidence
            # 5. ICD-10-CM IV.H: uncertain outpatient diagnoses are not codeable
            keys = _key_tokens(c.condition)
            outpatient = [ch for ch in own if (ch.encounter_type or "").lower() == "outpatient"]
            uncertain = any(UNCERTAIN.search(s) and keys & set(tokenize(s))
                            for ch in outpatient for s in _sentences(ch.text))
            if uncertain and (c.status != ConditionStatus.not_codeable_uncertain or c.icd10_code):
                out.violations.append(f"uncertain_diagnosis:{c.condition}")
                c.status, c.icd10_code, c.hcc_v28 = ConditionStatus.not_codeable_uncertain, None, None

        # 6. high-risk: MDD without antidepressant fills (checked by code, whatever the model did)
        if patient_id and any((c.icd10_code or "").startswith(("F32", "F33")) or "depress" in c.condition.lower()
                              for c in a.conditions):
            med = [r for r in tool_records if r.name == "check_medication_history" and r.status == "ok"
                   and str(r.args.get("patient_id", "")).upper() == patient_id
                   and r.args.get("drug_class") in ("antidepressant", "any")]  # never depend on the model's choice
            if not med:
                _, rec = tools.run("check_medication_history",
                                   f'{{"patient_id": "{patient_id}", "drug_class": "antidepressant"}}', invoked_by="verifier")
                out.extra_tool_records.append(rec)
                med = [rec] if rec.status == "ok" else []
            fills = [f for r in med for f in r.result.get("fills", []) if f.get("drug_class") == "antidepressant"]
            if med and not fills:
                out.risk_flags.append("mdd_without_antidepressant")

        # 7. high-risk: acute stroke language or code at an outpatient visit
        stroke_cond = any((c.icd10_code or "").startswith("I63") or STROKE_WORDS.search(c.condition) for c in a.conditions)
        acute_text = any(ACUTE_STROKE.search(sc.chunk.text) for sc in retrieval.chunks
                         if sc.chunk.doc_type == "chart_note" and sc.chunk.patient_id == patient_id
                         and (sc.chunk.encounter_type or "").lower() == "outpatient")
        if any((c.icd10_code or "").startswith("I63") for c in a.conditions) or (stroke_cond and acute_text):
            out.risk_flags.append("acute_stroke_outpatient")

        # 8. only a supported condition carries a code: a code/HCC next to an unsupported condition reads as
        #    submittable (e.g. CHF found only in past history). Runs after 6/7, which use the codes for flags.
        for c in a.conditions:
            if c.status != ConditionStatus.supported:
                c.icd10_code, c.hcc_v28 = None, None

        # response status follows the primary (first) condition
        if a.conditions and a.status not in (ResponseStatus.refused,):
            a.status = ResponseStatus(a.conditions[0].status.value)
        elif a.status == ResponseStatus.supported and not a.conditions:
            out.violations.append("supported_without_conditions")
            a.status = ResponseStatus.insufficient_evidence

    out.critical = any(v.startswith(CRITICAL_PREFIXES) for v in out.violations)
    return out
