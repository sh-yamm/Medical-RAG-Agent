from app.agent.tools import ToolRegistry
from app.config import Settings
from app.guardrails.verifier import extract_citation_ids, verify
from app.retrieval.retriever import RetrievalResult, ScoredChunk
from app.schemas import Chunk, LLMAnswer

S = Settings(_env_file=None)
TOOLS = ToolRegistry(S.data_dir)


def chunk(label, text, doc_type="chart_note", pid="P-102", enc="outpatient"):
    c = Chunk(chunk_id=f"{pid or 'G'}#{label}", doc_id=pid or "G-X", doc_type=doc_type,
              patient_id=pid if doc_type == "chart_note" else None, dos="2026-03-14" if pid else None,
              encounter_type=enc if doc_type == "chart_note" else None, section="Assessment and Plan", text=text)
    return ScoredChunk(c, 0.6, 0.03, label)


def retrieval(*chunks, pid="P-102"):
    return RetrievalResult(chunks=list(chunks), max_dense=0.6, gate_passed=True, patient_id=pid)


CHF_TEXT = "Chronic systolic (congestive) heart failure, EF 35% - stable. Continue furosemide 40 mg daily."


def answer(**over):
    cond = {"condition": "Chronic systolic heart failure", "status": "supported", "icd10_code": "I50.22",
            "hcc_v28": "HCC 226 (mock)", "meat": {"monitor": [], "evaluate": ["C1"], "assess": ["C1"], "treat": ["C1"]},
            "evidence_quotes": [{"citation": "C1", "quote": "Continue furosemide 40 mg daily"}]}
    cond.update(over.pop("cond", {}))
    base = {"status": "supported", "answer": "CHF is supported [C1].", "conditions": [cond], "citations": ["C1"],
            "missing_information": [], "self_confidence": "high"}
    base.update(over)
    return LLMAnswer.model_validate(base)


def lookup(term):
    return TOOLS.run("lookup_icd10_hcc", f'{{"term": "{term}"}}')[1]


def test_citation_extraction_formats():
    assert extract_citation_ids("a [C1, C3] b [C2][C4] c [C10]") == ["C1", "C3", "C2", "C4", "C10"]


def test_clean_answer_passes():
    out = verify(answer(), retrieval(chunk("C1", CHF_TEXT)), [lookup("chronic systolic heart failure")], TOOLS, "P-102")
    assert out.violations == [] and not out.critical
    assert out.answer.status.value == "supported" and out.answer.conditions[0].icd10_code == "I50.22"


def test_unknown_citation_removed_and_critical():
    a = answer(citations=["C1", "C9"], answer="CHF [C1][C9].")
    out = verify(a, retrieval(chunk("C1", CHF_TEXT)), [lookup("chronic systolic heart failure")], TOOLS, "P-102")
    assert "unknown_citation:C9" in out.violations and out.critical
    assert out.answer.citations == ["C1"]


def test_quote_not_found():
    a = answer(cond={"evidence_quotes": [{"citation": "C1", "quote": "patient started on digoxin"}]})
    out = verify(a, retrieval(chunk("C1", CHF_TEXT)), [lookup("chronic systolic heart failure")], TOOLS, "P-102")
    assert "quote_not_found:C1" in out.violations
    assert out.answer.conditions[0].evidence_quotes == []


def test_quote_fuzzy_match_accepted():
    a = answer(cond={"evidence_quotes": [{"citation": "C1", "quote": "continue  furosemide 40mg daily"}]})
    out = verify(a, retrieval(chunk("C1", CHF_TEXT)), [lookup("chronic systolic heart failure")], TOOLS, "P-102")
    assert not any(v.startswith("quote_not_found") for v in out.violations)


def test_code_not_from_tool_nulled():
    out = verify(answer(), retrieval(chunk("C1", CHF_TEXT)), [], TOOLS, "P-102")
    assert "code_not_from_tool:I50.22" in out.violations and out.critical
    assert out.answer.conditions[0].icd10_code is None and out.answer.conditions[0].hcc_v28 is None


def test_code_in_answer_text_not_from_tool():
    a = answer(answer="Code E11.9 applies [C1].")
    out = verify(a, retrieval(chunk("C1", CHF_TEXT)), [lookup("chronic systolic heart failure")], TOOLS, "P-102")
    assert "code_in_text_not_from_tool:E11.9" in out.violations and out.critical


def test_guideline_only_evidence_downgrades():
    g = chunk("C1", "MEAT: Monitor, Evaluate, Assess, Treat.", doc_type="guideline", pid=None)
    a = answer(cond={"evidence_quotes": []})
    out = verify(a, retrieval(g), [lookup("chronic systolic heart failure")], TOOLS, "P-102")
    assert any(v.startswith("no_patient_meat_evidence") for v in out.violations)
    assert out.answer.status.value == "insufficient_evidence"


def test_rule_out_forces_not_codeable():
    text = "Dyspnea on exertion with chronic cough - r/o COPD. Spirometry ordered."
    a = answer(answer="COPD documented [C1].",
               cond={"condition": "COPD", "icd10_code": "J44.9", "hcc_v28": "HCC 280 (mock)", "evidence_quotes": [],
                     "meat": {"monitor": [], "evaluate": [], "assess": ["C1"], "treat": []}})
    out = verify(a, retrieval(chunk("C1", text, pid="P-104"), pid="P-104"), [lookup("copd")], TOOLS, "P-104")
    assert out.answer.status.value == "not_codeable_uncertain"
    assert out.answer.conditions[0].icd10_code is None
    assert any(v.startswith("uncertain_diagnosis") for v in out.violations)


def test_rule_out_other_condition_not_affected():
    text = "1. Chronic cough - r/o COPD.\n2. Hypertension - controlled on amlodipine."
    a = answer(answer="HTN controlled [C1].",
               cond={"condition": "Hypertension", "icd10_code": "I10", "hcc_v28": None, "evidence_quotes": [],
                     "meat": {"monitor": [], "evaluate": [], "assess": ["C1"], "treat": ["C1"]}})
    out = verify(a, retrieval(chunk("C1", text, pid="P-104"), pid="P-104"), [lookup("hypertension")], TOOLS, "P-104")
    assert out.answer.status.value == "supported"


def test_mdd_triggers_med_check_and_flag():
    text = "Major depressive disorder, recurrent, moderate (PHQ-9 16). Start sertraline 50 mg daily."
    a = answer(answer="MDD supported [C1].",
               cond={"condition": "Major depressive disorder, recurrent, moderate", "icd10_code": "F33.1",
                     "hcc_v28": "HCC 155 (mock)", "evidence_quotes": []})
    out = verify(a, retrieval(chunk("C1", text, pid="P-106"), pid="P-106"),
                 [lookup("major depressive disorder recurrent moderate")], TOOLS, "P-106")
    assert "mdd_without_antidepressant" in out.risk_flags
    assert out.extra_tool_records and out.extra_tool_records[0].invoked_by == "verifier"


def test_mdd_flag_uses_model_tool_result():
    text = "Major depressive disorder, recurrent, moderate. Start sertraline."
    med = TOOLS.run("check_medication_history", '{"patient_id": "P-106", "drug_class": "antidepressant"}')[1]
    a = answer(answer="MDD [C1].", cond={"condition": "Major depressive disorder", "icd10_code": "F33.1",
                                          "hcc_v28": "HCC 155 (mock)", "evidence_quotes": []})
    out = verify(a, retrieval(chunk("C1", text, pid="P-106"), pid="P-106"),
                 [lookup("major depressive disorder recurrent moderate"), med], TOOLS, "P-106")
    assert "mdd_without_antidepressant" in out.risk_flags and out.extra_tool_records == []


def test_acute_stroke_text_flag():
    text = "1. Acute stroke - stable, continue secondary prevention with apixaban."
    a = answer(answer="History of stroke [C1].",
               cond={"condition": "History of stroke", "icd10_code": "Z86.73", "hcc_v28": None, "evidence_quotes": []})
    out = verify(a, retrieval(chunk("C1", text, pid="P-105"), pid="P-105"), [lookup("history of stroke")], TOOLS, "P-105")
    assert "acute_stroke_outpatient" in out.risk_flags


def test_guideline_answer_codes_removed():
    g = chunk("C1", "MEAT stands for Monitor, Evaluate, Assess, Treat.", doc_type="guideline", pid=None)
    a = answer(status="guideline_answer", answer="MEAT means... [C1]")
    out = verify(a, retrieval(g, pid=None), [lookup("chronic systolic heart failure")], TOOLS, None)
    assert "codes_in_guideline_answer" in out.violations
    assert out.answer.status.value == "guideline_answer"
    assert all(c.icd10_code is None for c in out.answer.conditions)


def test_code_removed_when_condition_not_supported():
    # e03: CHF only in PMH -> insufficient_evidence must not carry a submittable code/HCC
    a = answer(status="insufficient_evidence", cond={"status": "insufficient_evidence", "icd10_code": "I50.9",
                                                     "meat": {"monitor": [], "evaluate": [], "assess": [], "treat": []}})
    out = verify(a, retrieval(chunk("C1", "Past medical history: congestive heart failure.")),
                 [lookup("heart failure")], TOOLS, "P-102")
    c = out.answer.conditions[0]
    assert c.status.value == "insufficient_evidence" and c.icd10_code is None and c.hcc_v28 is None


def test_downgraded_condition_loses_code():
    a = answer(cond={"meat": {"monitor": [], "evaluate": [], "assess": [], "treat": []}, "evidence_quotes": []})
    out = verify(a, retrieval(chunk("C1", CHF_TEXT)), [lookup("chronic systolic heart failure")], TOOLS, "P-102")
    assert out.answer.conditions[0].status.value == "insufficient_evidence"
    assert out.answer.conditions[0].icd10_code is None


def test_mdd_check_ignores_model_lookup_of_other_drug_class():
    mdd = "Major depressive disorder, recurrent, moderate - PHQ-9 16. Start sertraline 50 mg daily."
    a = answer(answer="MDD is supported [C1].", cond={
        "condition": "Major depressive disorder, recurrent, moderate", "icd10_code": "F33.1",
        "evidence_quotes": [{"citation": "C1", "quote": "Start sertraline 50 mg daily"}]})
    statin = TOOLS.run("check_medication_history", '{"patient_id": "P-106", "drug_class": "statin"}')[1]
    out = verify(a, retrieval(chunk("C1", mdd, pid="P-106"), pid="P-106"),
                 [lookup("major depressive disorder recurrent moderate"), statin], TOOLS, "P-106")
    own = [r for r in out.extra_tool_records if r.invoked_by == "verifier"]
    assert own and own[0].args["drug_class"] == "antidepressant"
