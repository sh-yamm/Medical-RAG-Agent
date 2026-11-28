from app.config import get_settings
from app.ingest.chunker import chunk_document, estimate_tokens
from app.ingest.loader import Document, load_corpus
from app.ingest.phi import scrub


def test_load_corpus_reads_all_nine():
    docs = load_corpus(get_settings().corpus_dir)
    assert len(docs) == 9
    by_id = {d.doc_id: d for d in docs}
    assert by_id["P-102"].meta["encounter_type"] == "outpatient"
    assert by_id["G-MEAT"].meta["doc_type"] == "guideline"


def test_scrub_redacts_fake_identifiers():
    text = "Patient: Jordan Mock  MRN: 000123  DOB: 01/02/1950  Phone: 555-201-3344"
    clean, types = scrub(text)
    for secret in ("Jordan Mock", "000123", "01/02/1950", "555-201-3344"):
        assert secret not in clean
    assert {"NAME", "MRN", "PHONE", "DOB"} <= set(types)


def test_scrub_leaves_clinical_text():
    text = "HbA1c 8.1% on 2026-02-03, eGFR 52."
    assert scrub(text) == (text, [])


def _doc(body, **meta):
    base = {"doc_id": "X", "doc_type": "chart_note", "patient_id": "P-900", "dos": "2026-01-01",
            "encounter_type": "outpatient"}
    return Document(doc_id="X", meta={**base, **meta}, body=body)


def test_chunk_by_section():
    doc = _doc("## Subjective\nfeels ok\n## Objective\nBP 120/80\n## Assessment and Plan\nstable")
    chunks = chunk_document(doc)
    assert [c.chunk_id for c in chunks] == ["X#subjective-0", "X#objective-0", "X#assessment-and-plan-0"]
    assert chunks[0].patient_id == "P-900" and chunks[2].section == "Assessment and Plan"


def test_long_section_splits_with_overlap():
    sentences = " ".join(f"Sentence number {i} has some clinical words here." for i in range(100))
    chunks = chunk_document(_doc("## Assessment and Plan\n" + sentences), max_tokens=400, overlap=60)
    assert len(chunks) >= 3
    assert all(estimate_tokens(c.text) <= 400 for c in chunks)
    first_tail = chunks[0].text.split(". ")[-1].strip(". ")
    assert first_tail in chunks[1].text


def test_guideline_chunks_have_no_patient():
    docs = {d.doc_id: d for d in load_corpus(get_settings().corpus_dir)}
    chunks = chunk_document(docs["G-IVH"])
    assert chunks and all(c.patient_id is None and c.doc_type == "guideline" for c in chunks)
