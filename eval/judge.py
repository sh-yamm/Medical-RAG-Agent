"""LLM-as-judge for faithfulness: does every claim in the answer follow from the cited chunks?
Uses a different model family from the generator to reduce self-preference bias."""
import json

from app.agent.llm_client import ChatClient
from app.agent.parser import extract_json_object, strip_reasoning

# The judge is a reasoning model too: with thinking on it spent 2,999 of 3,000 tokens thinking and returned nothing.
# Faithfulness grading is read-and-compare, so thinking is switched off (measured: 7.5 s vs up to 282 s) and the
# budget still leaves room for the short residual reasoning it does anyway.
JUDGE_MAX_TOKENS = 3000

JUDGE_PROMPT = """You are grading a medical chart-review answer for FAITHFULNESS to its sources.
Score 1-5:
5 = every claim is directly supported by the cited source text
4 = minor imprecision, nothing unsupported
3 = one claim weakly supported or over-generalised
2 = at least one claim not supported by the sources
1 = mostly unsupported or contradicts the sources
Judge only support by the SOURCES below, not medical correctness from your own knowledge.
Return ONLY JSON: {"score": <1-5>, "rationale": "<one sentence>"}"""


def judge_faithfulness(client: ChatClient, judge_model: str, answer: str, sources: list[tuple[str, str]]) -> dict:
    src = "\n\n".join(f"[{label}] {text}" for label, text in sources)
    try:
        r = client.chat([{"role": "system", "content": JUDGE_PROMPT},
                         {"role": "user", "content": f"SOURCES:\n{src}\n\nANSWER:\n{answer}"}],
                        model=judge_model, max_tokens=JUDGE_MAX_TOKENS, reasoning=False)
        data = json.loads(extract_json_object(strip_reasoning(r.content)) or "{}")
        score = int(data["score"])
        return {"score": score if 1 <= score <= 5 else None, "rationale": str(data.get("rationale", ""))[:300]}
    except Exception as e:  # judge failures never fail the eval; they are reported as missing scores
        return {"score": None, "rationale": f"judge error: {type(e).__name__}"}
