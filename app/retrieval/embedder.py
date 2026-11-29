"""Embedding client for NVIDIA's OpenAI-compatible /embeddings endpoint, with an on-disk cache
(re-ingesting unchanged text costs nothing) and a fallback model."""
import hashlib
import json
import time
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from openai import OpenAI

from app.config import Settings


class EmbeddingUnavailable(Exception):
    """The index's embedding model cannot be reached and switching models would mix vector spaces."""


class Embedder(Protocol):
    def embed(self, texts: list[str], input_type: Literal["query", "passage"]) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype("float32")


class NvidiaEmbedder:
    batch_size = 32

    def __init__(self, settings: Settings, cache_dir: Path | None = None):
        self.s = settings
        self.client = OpenAI(base_url=settings.base_url, api_key=settings.nvidia_api_key,
                             timeout=settings.llm_timeout_s, max_retries=2)
        self.cache_path = Path(cache_dir or settings.cache_dir) / "embeddings.json"
        self.cache: dict[str, list[float]] = {}
        if self.cache_path.exists():
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self.last_latency_ms = 0
        self.model_used = settings.embed_model
        self.tokens_used = 0
        self.pinned = False  # True at query time: never switch away from the model the index was built with

    def _key(self, model: str, input_type: str, text: str) -> str:
        return hashlib.sha256(f"{model}|{input_type}|{text}".encode()).hexdigest()

    def _call(self, model: str, texts: list[str], input_type: str) -> list[list[float]]:
        resp = self.client.embeddings.create(
            model=model, input=texts, encoding_format="float",
            extra_body={"input_type": input_type, "truncate": "END"},
        )
        if resp.usage:
            self.tokens_used += resp.usage.total_tokens or 0
        return [d.embedding for d in resp.data]

    def embed(self, texts: list[str], input_type: Literal["query", "passage"]) -> np.ndarray:
        t0 = time.perf_counter()
        model = self.model_used
        missing = [t for t in texts if self._key(model, input_type, t) not in self.cache]
        for i in range(0, len(missing), self.batch_size):
            batch = missing[i:i + self.batch_size]
            try:
                vecs = self._call(model, batch, input_type)
            except Exception as e:
                # primary embedder unavailable -> switch model for the whole run (vectors must share a space)
                if self.pinned or model == self.s.embed_fallback_model:
                    raise EmbeddingUnavailable(f"{model}: {type(e).__name__}") from e
                model = self.model_used = self.s.embed_fallback_model
                return self.embed(texts, input_type)
            for t, v in zip(batch, vecs):
                self.cache[self._key(model, input_type, t)] = v
        if missing:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache), encoding="utf-8")
        out = np.array([self.cache[self._key(model, input_type, t)] for t in texts], dtype="float32")
        self.last_latency_ms = int((time.perf_counter() - t0) * 1000)
        return _normalise(out)
