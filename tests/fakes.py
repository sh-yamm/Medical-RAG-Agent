"""Offline test doubles for the network-facing protocols."""
import hashlib
import re

import numpy as np



STOP = set("a an and are as at be by does for from has have in is it its of on or the this to was what with which who".split())


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder (4096-d, L2-normalised, stopwords ignored).
    Its cosine scale is lower than a real model's, so tests use FAKE_TAU instead of the production gate_tau."""

    dim = 4096

    def embed(self, texts, input_type):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+", t.lower()):
                if tok in STOP:
                    continue
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class ScriptedChatClient:
    """Returns queued ChatResults in order; records every call."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def chat(self, messages, tools=None, model=None, temperature=0.0, max_tokens=1500, reasoning=True):
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools, "model": model,
                           "max_tokens": max_tokens, "reasoning": reasoning})
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def reply(content="", tool_calls=None, model="fake-model", fallback=False, finish_reason="stop"):
    from app.agent.llm_client import ChatResult, Usage

    return ChatResult(content=content, tool_calls=tool_calls or [], usage=Usage(100, 50, 10),
                      model=model, latency_ms=5, fallback_used=fallback, finish_reason=finish_reason)


def tool_call(name, arguments, id_="call_1"):
    from app.agent.llm_client import ToolCall

    return ToolCall(id=id_, name=name, arguments=arguments)


FAKE_TAU = 0.10
