"""In-memory index: FAISS (inner product over L2-normalised vectors = cosine) + BM25 + chunk metadata."""
import json
from dataclasses import dataclass
from pathlib import Path

import faiss

from app.retrieval.bm25 import BM25, tokenize
from app.schemas import Chunk


@dataclass
class IndexStore:
    chunks: list[Chunk]
    index: faiss.Index
    bm25: BM25
    embed_model: str = "unknown"

    @classmethod
    def build(cls, chunks: list[Chunk], embedder, embed_model: str = "unknown") -> "IndexStore":
        vecs = embedder.embed([c.text for c in chunks], "passage")
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        return cls(chunks, index, BM25([tokenize(c.text) for c in chunks]), embed_model)

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "faiss.index"))
        payload = {"embed_model": self.embed_model, "chunks": [c.model_dump() for c in self.chunks]}
        (directory / "chunks.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "IndexStore":
        directory = Path(directory)
        idx_path, meta_path = directory / "faiss.index", directory / "chunks.json"
        if not idx_path.exists() or not meta_path.exists():
            raise FileNotFoundError(f"No index in {directory}")
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        chunks = [Chunk(**c) for c in payload["chunks"]]
        return cls(chunks, faiss.read_index(str(idx_path)), BM25([tokenize(c.text) for c in chunks]),
                   payload.get("embed_model", "unknown"))
