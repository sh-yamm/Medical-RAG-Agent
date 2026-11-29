import pytest
from fastapi.testclient import TestClient

from app.agent.tools import ToolRegistry
from app.config import Settings
from app.ingest.chunker import chunk_document
from app.ingest.loader import load_corpus
from app.main import create_app
from app.pipeline import Pipeline
from app.retrieval.store import IndexStore
from app.schemas import QueryResponse
from tests.fakes import FAKE_TAU, FakeEmbedder, ScriptedChatClient

S = Settings(_env_file=None, gate_tau=FAKE_TAU)


def no_index_factory():
    raise FileNotFoundError("no index")


@pytest.fixture
def client_with_index():
    store = IndexStore.build([c for d in load_corpus(S.corpus_dir) for c in chunk_document(d)], FakeEmbedder())
    pipe = Pipeline(S, store, FakeEmbedder(), ScriptedChatClient([]), ToolRegistry(S.data_dir))
    return TestClient(create_app(pipeline_factory=lambda: pipe))


def test_health():
    c = TestClient(create_app(pipeline_factory=no_index_factory))
    assert c.get("/health").json() == {"status": "ok", "index_loaded": False}


def test_query_without_index_503():
    c = TestClient(create_app(pipeline_factory=no_index_factory))
    r = c.post("/query", json={"query": "Is CHF supported for P-102?"})
    assert r.status_code == 503 and "ingest" in r.json()["detail"]


def test_query_validation_422(client_with_index):
    assert client_with_index.post("/query", json={"query": ""}).status_code == 422
    assert client_with_index.post("/query", json={"query": "x", "patient_id": "102"}).status_code == 422


def test_query_returns_schema(client_with_index):
    r = client_with_index.post("/query", json={"query": "Is CHF supported for P-999?"})
    assert r.status_code == 200
    body = QueryResponse.model_validate(r.json())
    assert body.status.value == "refused"


def test_embedding_outage_returns_503():
    from app.retrieval.embedder import EmbeddingUnavailable

    class Down:
        def query(self, req):
            raise EmbeddingUnavailable("nvidia/nemotron-3.5-embed-8b unavailable")

    c = TestClient(create_app(pipeline_factory=lambda: Down()))
    r = c.post("/query", json={"query": "Is CHF supported for P-102?"})
    assert r.status_code == 503 and "embedding" in r.json()["detail"].lower()
