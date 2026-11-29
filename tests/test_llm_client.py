from types import SimpleNamespace

import httpx
import openai
import pytest

from app.agent import llm_client
from app.agent.llm_client import LLMUnavailable, NvidiaChatClient, Usage
from app.config import Settings

S = Settings(_env_file=None, nvidia_api_key="x", llm_max_retries=2, requests_per_minute=10_000)


def _completion(content="ok", model="m"):
    msg = SimpleNamespace(content=content, tool_calls=None)
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5,
                            completion_tokens_details=SimpleNamespace(reasoning_tokens=2))
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage, model=model)


def _rate_limit():
    req = httpx.Request("POST", "http://x")
    return openai.RateLimitError("429", response=httpx.Response(429, request=req), body=None)


class FakeCompletions:
    def __init__(self, fail_models):
        self.fail_models, self.models = fail_models, []

    def create(self, **kw):
        self.models.append(kw["model"])
        if kw["model"] in self.fail_models:
            raise _rate_limit()
        return _completion(model=kw["model"])


def _client(fail_models):
    c = NvidiaChatClient(S)
    fake = FakeCompletions(fail_models)
    c.client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    return c, fake


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)


def test_client_falls_back_on_rate_limit():
    c, fake = _client({S.llm_primary})
    r = c.chat([{"role": "user", "content": "hi"}])
    assert r.fallback_used and r.model == S.llm_fallback
    assert fake.models.count(S.llm_primary) == S.llm_max_retries


def test_client_primary_success_parses_usage():
    c, _ = _client(set())
    r = c.chat([{"role": "user", "content": "hi"}])
    assert not r.fallback_used and r.content == "ok"
    assert r.usage == Usage(10, 5, 2)


def test_client_raises_when_all_models_fail():
    c, _ = _client({S.llm_primary, S.llm_fallback})
    with pytest.raises(LLMUnavailable):
        c.chat([{"role": "user", "content": "hi"}])


def test_explicit_model_has_no_fallback():
    c, fake = _client({"judge"})
    with pytest.raises(LLMUnavailable):
        c.chat([{"role": "user", "content": "hi"}], model="judge")
    assert set(fake.models) == {"judge"}


def test_usage_add():
    assert Usage(1, 2, 3) + Usage(1, 1, 1) == Usage(2, 3, 4)


class RecordingCompletions:
    def __init__(self, finish="stop"):
        self.kwargs, self.finish = [], finish

    def create(self, **kw):
        self.kwargs.append(kw)
        c = _completion()
        c.choices[0].finish_reason = self.finish
        return c


def test_reasoning_off_sends_enable_thinking_false_and_reports_finish():
    c = NvidiaChatClient(S)
    rec = RecordingCompletions(finish="length")
    c.client = SimpleNamespace(chat=SimpleNamespace(completions=rec))
    r = c.chat([{"role": "user", "content": "hi"}], reasoning=False)
    assert rec.kwargs[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert r.finish_reason == "length"
    c.chat([{"role": "user", "content": "hi"}])
    assert "extra_body" not in rec.kwargs[1]


def test_model_gone_falls_back_without_retry():
    c, fake = _client(set())
    req = httpx.Request("POST", "http://x")

    def create(**kw):
        fake.models.append(kw["model"])
        if kw["model"] == S.llm_primary:
            raise openai.APIStatusError("410 Gone", response=httpx.Response(410, request=req), body=None)
        return _completion(model=kw["model"])

    fake.create = create
    r = c.chat([{"role": "user", "content": "hi"}])
    assert r.fallback_used and fake.models.count(S.llm_primary) == 1
