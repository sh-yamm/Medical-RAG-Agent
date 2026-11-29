import json

from app.agent.llm_client import LLMUnavailable
from app.agent.loop import format_context, run_agent
from app.agent.tools import ToolRegistry
from app.config import Settings
from app.retrieval.retriever import ScoredChunk
from app.schemas import Chunk
from tests.fakes import ScriptedChatClient, reply, tool_call

S = Settings(_env_file=None)
TOOLS = ToolRegistry(S.data_dir)
GOOD = json.dumps({"status": "supported", "answer": "CHF supported [C1].", "conditions": [], "citations": ["C1"],
                   "missing_information": [], "self_confidence": "high"})


def run(script, **kw):
    client = ScriptedChatClient(script)
    res = run_agent(client, TOOLS, "SYSTEM", "[C1] text", "Is CHF supported?", S, **kw)
    return res, client


def test_tool_call_then_answer():
    res, client = run([reply(tool_calls=[tool_call("lookup_icd10_hcc", '{"term": "chf"}')]), reply(GOOD)])
    assert res.answer.status.value == "supported"
    assert len(res.tool_records) == 1 and res.tool_records[0].status == "ok"
    tool_msgs = [m for m in client.calls[1]["messages"] if m["role"] == "tool"]
    assert tool_msgs and tool_msgs[0]["tool_call_id"] == "call_1"


def test_repair_after_malformed():
    res, client = run([reply(GOOD[:30]), reply(GOOD)])
    assert res.answer is not None and res.repair_attempts == 1
    assert "failed schema validation" in client.calls[1]["messages"][-1]["content"]


def test_gives_up_after_two_repairs():
    res, _ = run([reply("nope"), reply("still nope"), reply("{bad")])
    assert res.answer is None and res.error == "output_unparseable" and res.repair_attempts == 2


def test_turn_cap_forces_final_answer():
    loop_call = reply(tool_calls=[tool_call("lookup_icd10_hcc", '{"term": "chf"}')])
    res, client = run([loop_call, loop_call, loop_call, reply(GOOD)])
    assert client.calls[-1]["tools"] is None
    assert res.answer is not None and res.turns == S.max_agent_turns


def test_llm_unavailable_sets_error():
    res, _ = run([LLMUnavailable("down")])
    assert res.answer is None and res.error == "llm_unavailable"


def test_fault_malformed_triggers_repair():
    res, _ = run([reply(GOOD), reply(GOOD)], fault_malformed=True)
    assert res.answer is not None and res.repair_attempts == 1


def test_usage_accumulates():
    res, _ = run([reply(tool_calls=[tool_call("lookup_icd10_hcc", '{"term": "chf"}')]), reply(GOOD)])
    assert res.usage.prompt_tokens == 200


def _sc(label, words):
    c = Chunk(chunk_id=f"X#s-{label}", doc_id="X", doc_type="chart_note", patient_id="P-1", dos="2026-01-01",
              encounter_type="outpatient", section="S", text=" ".join(["word"] * words))
    return ScoredChunk(c, 0.5, 0.1, label)


def test_format_context_budget_drops_tail():
    text, dropped = format_context([_sc("C1", 100), _sc("C2", 100), _sc("C3", 100)], max_tokens=300)
    assert "[C1]" in text and "[C2]" in text and dropped == ["C3"]


def test_load_prompt_versions():
    from app.prompts import load_prompt

    v1, v2 = load_prompt(S.prompts_dir, "v1"), load_prompt(S.prompts_dir, "v2")
    assert v1 != v2 and "JSON" in v1 and "lookup_icd10_hcc" in v2


def test_truncated_reply_retries_without_reasoning():
    # regression (eval e05): reasoning consumed the whole token budget -> empty content, finish_reason=length
    res, client = run([reply("", finish_reason="length"), reply(GOOD)])
    assert res.answer is not None and res.repair_attempts == 1
    assert client.calls[1]["reasoning"] is False
    assert "token limit" in client.calls[1]["messages"][-1]["content"]


def test_judge_gets_enough_tokens_for_reasoning():
    from eval.judge import JUDGE_MAX_TOKENS, judge_faithfulness

    client = ScriptedChatClient([reply('{"score": 5, "rationale": "ok"}')])
    out = judge_faithfulness(client, "judge", "CHF [C1]", [("C1", "CHF stable")])
    assert out["score"] == 5 and client.calls[0]["max_tokens"] == JUDGE_MAX_TOKENS >= 3000


def test_reasoning_setting_off_applies_to_all_calls():
    s = Settings(_env_file=None, llm_reasoning=False)
    client = ScriptedChatClient([reply(tool_calls=[tool_call("lookup_icd10_hcc", '{"term": "chf"}')]), reply(GOOD)])
    run_agent(client, TOOLS, "SYSTEM", "[C1] text", "q", s)
    assert [c["reasoning"] for c in client.calls] == [False, False]


def test_judge_runs_with_thinking_off():
    # measured: with thinking on, mistral-large-4 spent 2,999 of 3,000 tokens reasoning and returned "" (KeyError)
    from eval.judge import judge_faithfulness

    client = ScriptedChatClient([reply('{"score": 4, "rationale": "ok"}')])
    assert judge_faithfulness(client, "judge", "CHF [C1]", [("C1", "CHF stable")])["score"] == 4
    assert client.calls[0]["reasoning"] is False
