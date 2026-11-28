"""Turn raw model text into a validated `LLMAnswer`, or a ParseError listing exactly what is wrong.

Why not `json.loads(text)` or a greedy `\\{.*\\}` regex: every model we use is a reasoning model. Replies can
carry `<think>` blocks (sometimes unclosed), code fences, a draft object followed by a final object, and
braces inside string values. A greedy regex spans from the first draft `{` to the last `}`, producing
invalid JSON or the wrong object. We scan braces with string/escape awareness and take the LAST complete
top-level object."""
import json
import re

from pydantic import ValidationError

from app.schemas import LLMAnswer

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCE = re.compile(r"```(?:json)?", re.I)


class ParseError(Exception):
    def __init__(self, errors: list[str], raw: str = ""):
        super().__init__("; ".join(errors))
        self.errors = errors
        self.raw = raw


def strip_reasoning(text: str) -> str:
    text = _THINK.sub("", text or "")
    low = text.lower()
    if "<think>" in low:  # unclosed reasoning block: drop everything up to the first brace after it
        start = low.index("<think>")
        brace = text.find("{", start)
        text = text[:start] + (text[brace:] if brace != -1 else "")
    return _FENCE.sub("", text)


def extract_json_object(text: str) -> str | None:
    objects, depth, start, in_str, esc = [], 0, -1, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"' and depth > 0:
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                objects.append(text[start:i + 1])
    return objects[-1] if objects else None


def parse_answer(text: str) -> LLMAnswer:
    cleaned = strip_reasoning(text)
    candidate = extract_json_object(cleaned)
    if candidate is None:
        raise ParseError(["no complete JSON object found in the reply (truncated or prose only)"], raw=text)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as e:
        raise ParseError([f"invalid JSON: {e.msg} at position {e.pos}"], raw=text)
    try:
        return LLMAnswer.model_validate(data)
    except ValidationError as e:
        errs = [f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}" for err in e.errors()]
        raise ParseError(errs, raw=text)


def repair_message(error: ParseError) -> dict:
    lines = "\n".join(f"- {m[:200]}" for m in error.errors[:8])
    return {"role": "user", "content": (
        "Your previous reply could not be accepted because it failed schema validation:\n"
        f"{lines}\n"
        "Fix these problems. Do not add new facts and do not change citations. "
        "Return ONLY the corrected JSON object matching the schema - no prose, no code fences.")}
