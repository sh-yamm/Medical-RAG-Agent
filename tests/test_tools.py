from app.agent.tools import TOOL_SPECS, ToolRegistry, codes_returned
from app.config import Settings

S = Settings(_env_file=None)


def reg(**kw):
    return ToolRegistry(S.data_dir, timeout_s=kw.pop("timeout_s", 3.0), **kw)


def test_tool_specs_names():
    assert {t["function"]["name"] for t in TOOL_SPECS} == {"lookup_icd10_hcc", "check_medication_history"}


def test_lookup_by_synonym():
    result, rec = reg().run("lookup_icd10_hcc", '{"term": "chronic systolic heart failure"}')
    assert rec.status == "ok"
    assert result["matches"][0]["icd10"] == "I50.22"
    assert result["matches"][0]["hcc_v28"] == "HCC 226 (mock)"


def test_lookup_by_code():
    result, _ = reg().run("lookup_icd10_hcc", '{"term": "E11.22"}')
    assert result["matches"][0]["icd10"] == "E11.22"


def test_lookup_no_match_empty():
    result, rec = reg().run("lookup_icd10_hcc", '{"term": "dragon pox"}')
    assert result["matches"] == [] and rec.status == "ok"


def test_med_history_no_antidepressant_for_p106():
    result, rec = reg().run("check_medication_history", '{"patient_id": "P-106", "drug_class": "antidepressant"}')
    assert result["fills"] == [] and rec.status == "ok"


def test_med_history_any_returns_all():
    result, _ = reg().run("check_medication_history", '{"patient_id": "P-102", "drug_class": "any"}')
    assert len(result["fills"]) == 3


def test_tool_bad_args_returns_error():
    result, rec = reg().run("lookup_icd10_hcc", "{not json")
    assert rec.status == "error" and "error" in result


def test_tool_missing_arg_returns_error():
    result, rec = reg().run("lookup_icd10_hcc", "{}")
    assert rec.status == "error" and "term" in result["error"]


def test_unknown_tool_returns_error():
    result, rec = reg().run("delete_everything", "{}")
    assert rec.status == "error"


def test_tool_timeout_fault():
    result, rec = reg(timeout_s=0.2, fault_timeout=True).run("lookup_icd10_hcc", '{"term": "copd"}')
    assert rec.status == "timeout" and "error" in result


def test_codes_returned():
    _, r1 = reg().run("lookup_icd10_hcc", '{"term": "copd"}')
    assert "J44.9" in codes_returned([r1])


def test_lookup_ignores_punctuation():
    # regression: model passed the documented phrase with commas and only got F32.9
    result, _ = reg().run("lookup_icd10_hcc", '{"term": "major depressive disorder, recurrent, moderate"}')
    assert result["matches"][0]["icd10"] == "F33.1"


def test_tool_wrong_type_args_return_error_not_crash():
    r = reg()
    for name, args in [("lookup_icd10_hcc", '{"term": 123}'), ("lookup_icd10_hcc", '{"term": ["copd"]}'),
                       ("check_medication_history", '{"patient_id": 106, "drug_class": "antidepressant"}')]:
        result, rec = r.run(name, args)
        assert rec.status == "error" and "error" in result, (name, args)


def test_tool_internal_exception_returns_error_data():
    r = reg()
    r.lookup_icd10_hcc = lambda term: 1 / 0
    result, rec = r.run("lookup_icd10_hcc", '{"term": "copd"}')
    assert rec.status == "error" and "ZeroDivisionError" in result["error"]
