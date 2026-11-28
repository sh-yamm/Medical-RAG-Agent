"""Live tests against the real NVIDIA endpoint. Run with: pytest -m live"""
import pytest

from app.config import get_settings

pytestmark = pytest.mark.live
S = get_settings()
needs_key = pytest.mark.skipif(not S.nvidia_api_key, reason="NVIDIA_API_KEY not set")


@needs_key
def test_live_embed(tmp_path):
    from app.retrieval.embedder import NvidiaEmbedder

    vecs = NvidiaEmbedder(S, cache_dir=tmp_path).embed(["heart failure", "knee pain"], "passage")
    assert vecs.shape == (2, 4096)
