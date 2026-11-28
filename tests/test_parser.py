import json

import pytest

from app.agent.parser import ParseError, extract_json_object, parse_answer, repair_message, strip_reasoning

GOOD = {"status": "supported", "answer": "CHF supported [C1].", "conditions": [], "citations": ["C1"],
        "missing_information": [], "self_confidence": "high"}


def test_strip_think_block():
    assert strip_reasoning("<think>hmm {draft}</think>\n{\"a\": 1}").strip() == '{"a": 1}'


def test_strip_unclosed_leading_think():
    assert strip_reasoning("<think>reasoning that never closes\n{\"a\": 1}").strip() == '{"a": 1}'


def test_extract_from_prose_and_fences():
    text = "Here is the result:\n```json\n" + json.dumps(GOOD) + "\n```\nThanks!"
    assert json.loads(extract_json_object(text)) == GOOD


def test_extract_handles_braces_in_strings():
    obj = {**GOOD, "answer": "use {x} and \"}\" [C1]"}
    assert json.loads(extract_json_object("prefix " + json.dumps(obj) + " suffix")) == obj


def test_extract_returns_last_object():
    text = 'draft: {"status": "refused"} final: ' + json.dumps(GOOD)
    assert json.loads(extract_json_object(text))["status"] == "supported"


def test_extract_none_when_absent():
    assert extract_json_object("no json here") is None


def test_parse_answer_ok():
    assert parse_answer(json.dumps(GOOD)).status.value == "supported"


def test_partial_json_raises_parse_error():
    with pytest.raises(ParseError) as e:
        parse_answer(json.dumps(GOOD)[:40])
    assert any("no complete JSON object" in m for m in e.value.errors)


def test_extra_field_reported():
    with pytest.raises(ParseError) as e:
        parse_answer(json.dumps({**GOOD, "icd_codes": ["I50.22"]}))
    assert any("icd_codes" in m for m in e.value.errors)


def test_repair_message_contains_errors():
    err = ParseError(["status: Input should be 'supported'"], raw="{}")
    msg = repair_message(err)
    assert msg["role"] == "user" and "status" in msg["content"] and "ONLY" in msg["content"]
