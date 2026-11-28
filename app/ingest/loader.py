"""Load markdown documents with YAML frontmatter."""
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Document:
    doc_id: str
    meta: dict
    body: str


def parse_document(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        raise ValueError("document has no YAML frontmatter")
    _, front, body = text.split("---", 2)
    meta = yaml.safe_load(front) or {}
    return {k: (str(v) if v is not None else None) for k, v in meta.items()}, body.strip()


def load_corpus(corpus_dir: Path) -> list[Document]:
    docs = []
    for path in sorted(Path(corpus_dir).rglob("*.md")):
        meta, body = parse_document(path.read_text(encoding="utf-8"))
        doc_id = meta.get("doc_id") or path.stem
        docs.append(Document(doc_id=doc_id, meta=meta, body=body))
    return sorted(docs, key=lambda d: d.doc_id)
