"""The reasoning loop: model <-> tools, then parse/validate with a bounded repair path."""
import json
import time
from dataclasses import dataclass, field

from app.agent.llm_client import ChatClient, LLMUnavailable, Usage
from app.agent.parser import ParseError, parse_answer, repair_message
from app.agent.tools import TOOL_SPECS, ToolRegistry
from app.config import Settings
from app.ingest.chunker import estimate_tokens
from app.retrieval.retriever import ScoredChunk
from app.schemas import LLMAnswer, ToolCallRecord

TRUNCATED_NUDGE = ("Your previous reply was cut off by the token limit before any JSON was produced. "
                   "Do not think at length. Reply now with ONLY the final JSON object.")
FINAL_TURN_NUDGE = ("Tool budget exhausted. Using only the context and tool results above, "
                    "return your final JSON object now.")


@dataclass
class AgentResult:
    answer: LLMAnswer | None = None
    raw_text: str = ""
    tool_records: list[ToolCallRecord] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    model: str | None = None
    fallback_used: bool = False
    repair_attempts: int = 0
    turns: int = 0
    error: str | None = None
    latency_ms: int = 0
    parse_errors: list[str] = field(default_factory=list)  # error text only, never model content
    escalated: bool = False


def format_context(chunks: list[ScoredChunk], max_tokens: int) -> tuple[str, list[str]]:
    """Render retrieved chunks as labelled blocks; drop lowest-ranked blocks beyond the token budget
    (the first block is always kept)."""
    blocks, dropped, used = [], [], 0
    for sc in chunks:
        c = sc.chunk
        who = f"patient {c.patient_id} | dos {c.dos} | {c.encounter_type}" if c.doc_type == "chart_note" else "guideline"
        block = f"[{sc.label}] (chunk_id={c.chunk_id} | {c.doc_type} | {who} | section: {c.section})\n{c.text}"
        cost = estimate_tokens(block)
        if blocks and used + cost > max_tokens:
            dropped.append(sc.label)
            continue
        blocks.append(block)
        used += cost
    return "\n\n".join(blocks), dropped


def run_agent(client: ChatClient, tools: ToolRegistry, system_prompt: str, context: str, question: str,
              settings: Settings, fault_malformed: bool = False) -> AgentResult:
    t0 = time.perf_counter()
    res = AgentResult()
    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}"},
    ]

    last_finish = {"reason": "stop"}

    def call(with_tools: bool, reasoning: bool | None = None):
        reasoning = settings.llm_reasoning if reasoning is None else reasoning
        r = client.chat(messages, tools=TOOL_SPECS if with_tools else None, max_tokens=settings.llm_max_tokens,
                        reasoning=reasoning)
        last_finish["reason"] = r.finish_reason
        res.usage = res.usage + r.usage
        res.model = r.model
        res.fallback_used = res.fallback_used or r.fallback_used
        return r

    try:
        final = None
        for turn in range(1, settings.max_agent_turns + 1):
            res.turns = turn
            last = turn == settings.max_agent_turns
            if last:
                messages.append({"role": "user", "content": FINAL_TURN_NUDGE})
            r = call(with_tools=not last)
            if r.tool_calls and not last:
                messages.append({"role": "assistant", "content": r.content or "", "tool_calls": [
                    {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments}}
                    for tc in r.tool_calls]})
                for tc in r.tool_calls:
                    result, rec = tools.run(tc.name, tc.arguments)
                    res.tool_records.append(rec)
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})
                continue
            final = r.content or ""
            break

        if fault_malformed:  # demo: simulate a reply cut off mid-stream
            final = final[: len(final) // 2]

        while True:
            res.raw_text = final
            try:
                res.answer = parse_answer(final)
                break
            except ParseError as e:
                res.parse_errors += [str(x)[:200] for x in e.errors[:3]]
                if res.repair_attempts >= settings.max_repairs:
                    res.error = "output_unparseable"
                    break
                res.repair_attempts += 1
                if last_finish["reason"] == "length" and not final.strip():
                    # reasoning ate the whole budget: ask again with thinking switched off
                    messages.append({"role": "user", "content": TRUNCATED_NUDGE})
                else:
                    messages.append({"role": "assistant", "content": final})
                    messages.append(repair_message(e))
                # repairs are formatting work: no tools, no long reasoning
                final = call(with_tools=False, reasoning=False).content or ""
    except LLMUnavailable:
        res.error = "llm_unavailable"
    res.latency_ms = int((time.perf_counter() - t0) * 1000)
    return res
