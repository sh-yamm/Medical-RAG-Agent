import pytest

from app.config import Settings
from app.retrieval.embedder import EmbeddingUnavailable, NvidiaEmbedder

S = Settings(_env_file=None, nvidia_api_key="x")


def _down(model, texts, input_type):
    if model == S.embed_model:
        raise RuntimeError("503 from primary")
    return [[1.0, 0.0] for _ in texts]


def test_pinned_embedder_never_switches_vector_space(tmp_path):
    e = NvidiaEmbedder(S, cache_dir=tmp_path)
    e.pinned = True  # query time: vectors must match the index's model
    e._call = _down
    with pytest.raises(EmbeddingUnavailable):
        e.embed(["chf"], "query")
    assert e.model_used == S.embed_model


def test_unpinned_embedder_falls_back_at_ingest(tmp_path):
    e = NvidiaEmbedder(S, cache_dir=tmp_path)
    e._call = _down
    assert e.embed(["chf"], "passage").shape == (1, 2) and e.model_used == S.embed_fallback_model


def test_build_pipeline_pins_query_embedder(tmp_path):
    from app.factory import build_pipeline
    from app.ingest.chunker import chunk_document
    from app.ingest.loader import load_corpus
    from app.retrieval.store import IndexStore
    from tests.fakes import FakeEmbedder, ScriptedChatClient

    s = S.model_copy(update={"index_dir": tmp_path / "index", "cache_dir": tmp_path, "logs_dir": tmp_path})
    chunks = [c for d in load_corpus(s.corpus_dir) for c in chunk_document(d)]
    IndexStore.build(chunks, FakeEmbedder(), s.embed_model).save(s.index_dir)
    p = build_pipeline(s, client=ScriptedChatClient([]))
    assert p.embedder.pinned and p.embedder.model_used == s.embed_model
