import numpy as np
import pytest

from app.config import Settings
from app.ingest.chunker import chunk_document
from app.ingest.loader import load_corpus
from app.retrieval.bm25 import BM25, tokenize
from app.retrieval.retriever import resolve_patient, retrieve, rrf
from app.retrieval.store import IndexStore
from tests.fakes import FAKE_TAU, FakeEmbedder

S = Settings(_env_file=None, gate_tau=FAKE_TAU)


@pytest.fixture(scope="module")
def store():
    chunks = [c for d in load_corpus(S.corpus_dir) for c in chunk_document(d)]
    return IndexStore.build(chunks, FakeEmbedder())


def test_bm25_ranks_abbreviation_match():
    docs = [tokenize("patient with heart failure on furosemide"), tokenize("knee osteoarthritis pain")]
    scores = BM25(docs).scores(tokenize("CHF"))
    assert scores[0] > scores[1]


def test_rrf_merges_rankings():
    fused = rrf([["a", "b", "c"], ["b", "c", "a"]], k=60)
    assert fused[0][0] == "b"
    assert {x for x, _ in fused} == {"a", "b", "c"}


def test_store_roundtrip(store, tmp_path):
    store.save(tmp_path)
    loaded = IndexStore.load(tmp_path)
    assert [c.chunk_id for c in loaded.chunks] == [c.chunk_id for c in store.chunks]
    assert loaded.index.ntotal == len(store.chunks)


def test_store_load_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        IndexStore.load(tmp_path / "nope")


def test_resolve_patient():
    assert resolve_patient("Is CHF supported for P-102?", None) == "P-102"
    assert resolve_patient("anything", "P-101") == "P-101"
    assert resolve_patient("what is MEAT", None) is None


def test_retrieve_filters_to_patient(store):
    r = retrieve(store, FakeEmbedder(), "Is heart failure supported for P-102?", None, None, S)
    assert r.gate_passed
    assert all(sc.chunk.doc_type == "guideline" or sc.chunk.patient_id == "P-102" for sc in r.chunks)
    assert any(sc.chunk.patient_id == "P-102" for sc in r.chunks)


def test_gate_unknown_patient(store):
    r = retrieve(store, FakeEmbedder(), "Is CHF supported for P-999?", None, None, S)
    assert not r.gate_passed and r.gate_reason == "unknown_patient"


def test_gate_low_similarity(store):
    strict = Settings(_env_file=None, gate_tau=0.99)
    r = retrieve(store, FakeEmbedder(), "Is CHF supported for P-102?", None, None, strict)
    assert not r.gate_passed and r.gate_reason == "low_similarity"


def test_patient_required_for_coding_query(store):
    r = retrieve(store, FakeEmbedder(), "Is the furosemide dose for heart failure adequate?", None, None, S)
    assert not r.gate_passed and r.gate_reason == "patient_required"


def test_guideline_query_without_patient_passes(store):
    r = retrieve(store, FakeEmbedder(), "What does MEAT stand for in risk adjustment documentation?", None, None, S)
    assert r.gate_passed and r.is_guideline_query
    assert r.chunks[0].chunk.doc_type == "guideline"


def test_labels_sequential(store):
    r = retrieve(store, FakeEmbedder(), "Is CHF supported for P-102?", None, None, S)
    assert [sc.label for sc in r.chunks] == [f"C{i}" for i in range(1, len(r.chunks) + 1)]
    assert len(r.chunks) <= S.top_k_final
    assert isinstance(r.max_dense, float) and not np.isnan(r.max_dense)


def test_expand_query_adds_abbreviation_meaning():
    from app.retrieval.bm25 import expand_query

    assert "heart failure" in expand_query("Is CHF supported for P-102?")
    assert expand_query("What does MEAT stand for?") == "What does MEAT stand for?"


def test_offcorpus_without_patient_is_low_similarity(store):
    r = retrieve(store, FakeEmbedder(), "capital city of France", None, None, S)
    assert not r.gate_passed and r.gate_reason == "low_similarity"


def test_default_gate_tau_measured():
    assert Settings(_env_file=None).gate_tau == 0.22


def test_gate_refuses_when_patient_has_no_note_on_dos(store):
    lax = Settings(_env_file=None, gate_tau=0.0)  # guideline chunks alone must not let it through
    r = retrieve(store, FakeEmbedder(), "Is CHF supported for P-102?", "P-102", "2020-01-01", lax)
    assert not r.gate_passed and r.gate_reason == "no_note_for_dos" and r.dos == "2020-01-01"


def test_gate_passes_with_matching_dos(store):
    dos = next(c.dos for c in store.chunks if c.patient_id == "P-102")
    r = retrieve(store, FakeEmbedder(), "Is chronic systolic heart failure supported for P-102?", "P-102", dos, S)
    assert r.gate_passed and all(sc.chunk.dos in (dos, None) for sc in r.chunks)
