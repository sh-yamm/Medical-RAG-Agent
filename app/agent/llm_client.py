"""Chat client for NVIDIA's OpenAI-compatible endpoint.

Failure handling: retries transient errors (429, timeout, connection, 5xx) with exponential backoff + jitter,
then fails over to a second model. A client-side token bucket keeps us under the free tier's request rate,
because the endpoint does not return rate-limit headers we could react to."""
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Protocol

import openai
from openai import OpenAI

from app.config import Settings

TRANSIENT = (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.prompt_tokens + other.prompt_tokens,
                     self.completion_tokens + other.completion_tokens,
                     self.reasoning_tokens + other.reasoning_tokens)


@dataclass
class ChatResult:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    latency_ms: int = 0
    fallback_used: bool = False
    finish_reason: str = "stop"  # "length" = token budget exhausted (often entirely by reasoning tokens)


class LLMUnavailable(Exception):
    pass


class ChatClient(Protocol):
    def chat(self, messages: list[dict], tools: list[dict] | None = None, model: str | None = None,
             temperature: float = 0.0, max_tokens: int = 1500, reasoning: bool = True) -> ChatResult: ...


class _TokenBucket:
    def __init__(self, per_minute: int):
        self.rate = per_minute / 60.0
        self.capacity = max(1.0, float(per_minute) / 6)
        self.tokens = self.capacity
        self.last = time.monotonic()
        self.lock = threading.Lock()

    def acquire(self) -> None:
        with self.lock:
            now = time.monotonic()
            self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
            self.last = now
            if self.tokens < 1:
                time.sleep((1 - self.tokens) / self.rate)
                self.tokens = 0
            else:
                self.tokens -= 1


class NvidiaChatClient:
    def __init__(self, settings: Settings):
        self.s = settings
        self.client = OpenAI(base_url=settings.base_url, api_key=settings.nvidia_api_key or "missing",
                             timeout=settings.llm_timeout_s, max_retries=0)
        self.bucket = _TokenBucket(settings.requests_per_minute)

    def _once(self, model: str, messages, tools, temperature, max_tokens, reasoning) -> ChatResult:
        kwargs = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
        if tools:
            kwargs.update(tools=tools, tool_choice="auto")
        if not reasoning:  # Nemotron chat-template switch: answer directly, no thinking tokens
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        self.bucket.acquire()
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        u = resp.usage
        details = getattr(u, "completion_tokens_details", None) if u else None
        usage = Usage(getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0,
                      (getattr(details, "reasoning_tokens", 0) or 0) if details else 0)
        calls = [ToolCall(c.id, c.function.name, c.function.arguments or "{}") for c in (msg.tool_calls or [])]
        return ChatResult(msg.content or "", calls, usage, model, int((time.perf_counter() - t0) * 1000),
                          finish_reason=getattr(resp.choices[0], "finish_reason", None) or "stop")

    def _with_retries(self, model, *args) -> ChatResult:
        last = None
        for attempt in range(self.s.llm_max_retries):
            try:
                return self._once(model, *args)
            except openai.APIStatusError as e:
                if e.status_code in (404, 410):  # model retired/unknown: retrying cannot help, go to the fallback model
                    raise LLMUnavailable(f"{model}: HTTP {e.status_code}") from e
                if not isinstance(e, TRANSIENT):
                    raise
                last = e
            except TRANSIENT as e:
                last = e
                if attempt < self.s.llm_max_retries - 1:
                    time.sleep(min(2 ** attempt + random.uniform(0, 1), 10))
        raise LLMUnavailable(f"{model}: {type(last).__name__}: {last}")

    def chat(self, messages, tools=None, model=None, temperature=0.0, max_tokens=1500, reasoning=True) -> ChatResult:
        args = (messages, tools, temperature, max_tokens, reasoning)
        if model:  # explicit model (e.g. judge): no silent substitution
            return self._with_retries(model, *args)
        try:
            return self._with_retries(self.s.llm_primary, *args)
        except LLMUnavailable:
            r = self._with_retries(self.s.llm_fallback, *args)
            r.fallback_used = True
            return r
