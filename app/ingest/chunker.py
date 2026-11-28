"""Section-aware chunking.

Chart notes are split at SOAP headings: MEAT evidence is sentence-level and the section a sentence sits in
("Assessment and Plan" vs "Past Medical History") changes what it means, so a section is the natural unit.
Sections over `max_tokens` are split into sentence windows with `overlap` tokens carried forward, so a
sentence near a boundary is never orphaned from its neighbour.
"""
import math
import re

from app.ingest.loader import Document
from app.schemas import Chunk

_SENT = re.compile(r"(?<=[.!?])\s+")


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text.split()) * 1.3)


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def _sections(body: str) -> list[tuple[str, str]]:
    out, title, buf = [], "header", []
    for line in body.splitlines():
        if line.startswith("## "):
            out.append((title, "\n".join(buf).strip()))
            title, buf = line[3:].strip(), []
        else:
            buf.append(line)
    out.append((title, "\n".join(buf).strip()))
    return [(t, txt) for t, txt in out if txt]


def _windows(text: str, max_tokens: int, overlap: int) -> list[str]:
    if estimate_tokens(text) <= max_tokens:
        return [text]
    sentences = _SENT.split(text)
    windows, cur = [], []
    for s in sentences:
        if cur and estimate_tokens(" ".join(cur + [s])) > max_tokens:
            windows.append(" ".join(cur))
            carry, tok = [], 0
            for prev in reversed(cur):
                tok += estimate_tokens(prev)
                if tok > overlap:
                    break
                carry.insert(0, prev)
            cur = carry
        cur.append(s)
    if cur:
        windows.append(" ".join(cur))
    return windows


def chunk_document(doc: Document, max_tokens: int = 400, overlap: int = 60) -> list[Chunk]:
    m = doc.meta
    is_note = m.get("doc_type") == "chart_note"
    chunks = []
    for title, text in _sections(doc.body):
        if title == "header" and is_note:
            continue  # banner + identifiers only; no clinical content
        for n, piece in enumerate(_windows(text, max_tokens, overlap)):
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}#{slug(title)}-{n}",
                doc_id=doc.doc_id,
                doc_type=m.get("doc_type", "guideline"),
                patient_id=m.get("patient_id") if is_note else None,
                dos=m.get("dos") if is_note else None,
                encounter_type=m.get("encounter_type") if is_note else None,
                section=title,
                text=piece,
            ))
    return chunks
