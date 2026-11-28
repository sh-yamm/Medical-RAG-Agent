import pytest
from pydantic import ValidationError

from app.config import Settings
from app.schemas import LLMAnswer, LLMCondition, QueryRequest

VALID = {
    "status": "supported",
    "answer": "CHF supported [C1].",
    "conditions": [],
    "citations": ["C1"],
    "missing_information": [],
    "self_confidence": "high",
}


def test_llm_answer_rejects_extra_field():
    with pytest.raises(ValidationError):
        LLMAnswer(**VALID, surprise="x")


def test_llm_answer_rejects_unknown_status():
    with pytest.raises(ValidationError):
        LLMAnswer(**{**VALID, "status": "maybe"})


def test_condition_status_excludes_refused():
    with pytest.raises(ValidationError):
        LLMCondition(condition="CHF", status="refused", icd10_code=None, hcc_v28=None,
                     meat={"monitor": [], "evaluate": [], "assess": [], "treat": []}, evidence_quotes=[])


def test_query_request_patient_pattern():
    with pytest.raises(ValidationError):
        QueryRequest(query="x", patient_id="P-12")
    assert QueryRequest(query="x", patient_id="P-102").patient_id == "P-102"


def test_settings_defaults():
    s = Settings(_env_file=None)
    assert s.gate_tau == 0.30
    assert s.rrf_k == 60
    assert s.llm_primary == "nvidia/nemotron-3.5-super-vl-120b-a12b"
