# Medical-RAG-Agent

**A grounded GenAI micro-service for HCC risk-adjustment chart review.** Ask whether a diagnosis is supported in a patient's
note; get back schema-validated JSON with **MEAT evidence** (Monitor / Evaluate / Assess / Treat), **inline citations** to the
exact chunk, **ICD-10/HCC codes that come only from a lookup tool**, a computed **confidence**, **missing-information** list and
a **human-review** signal. When the corpus can't support an answer, it **refuses instead of guessing**.

> All documents, codes, HCC labels and pharmacy data are **synthetic / mock**. No real PHI. HCC labels are illustrative, not CMS data.

Built for the RAAPID Applied AI Engineer take-home. Docs: [architecture note](docs/architecture_note.md) ·
[Task 2 answers](docs/task2_answers.md) · [demo script](docs/demo_script.md) · [eval results](eval/) · [prompt changelog](prompts/CHANGELOG.md) ·
[design spec](docs/superpowers/specs/2026-11-29-meat-evidence-assistant-design.md)

## How it works

```
INGEST  corpus/*.md ─► PHI scrub ─► SOAP-section chunker ─► nemotron-3.5-embed-8b ─► FAISS (cosine) + BM25
QUERY   request ─► hybrid retrieval (dense ⊕ BM25, RRF) scoped to patient + guidelines
        ─► GATE 1: unknown patient / no note on that DOS / off-corpus / patient missing ─► REFUSED (no LLM call, $0)
        ─► agent loop (nemotron-3.5-super-120b, fallback lightning-30b) ⇄ tools:
               lookup_icd10_hcc(term)            check_medication_history(patient, class)
        ─► strip <think> ─► extract last JSON object ─► Pydantic ─► repair ×2 ─► fallback
        ─► GROUNDING VERIFIER (deterministic): citations exist · quotes are verbatim · codes came from the tool ·
           guideline ≠ patient evidence · outpatient "r/o / probable" not codeable · high-risk flags
        ─► confidence (from signals, not the model's word) ─► human_review ─► JSON + trace log
```

| Scenario (synthetic) | What the service returns |
|---|---|
| P-101 T2DM with diabetic CKD, P-102 chronic systolic CHF | `supported` + E11.22 / I50.22 from the tool, MEAT citations |
| P-103 CHF only in past history | `insufficient_evidence` |
| P-104 "r/o COPD" (outpatient) | `not_codeable_uncertain`, code nulled (ICD-10-CM IV.H) |
| P-105 "acute stroke" at an outpatient follow-up | flag `acute_stroke_outpatient` → coder review |
| P-106 MDD, antidepressant prescribed but never filled | flag `mdd_without_antidepressant` (pharmacy tool) |
| Off-corpus question / unknown patient | `refused` before any LLM call |

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env          # put your NVIDIA API key (build.nvidia.com) in NVIDIA_API_KEY
python cli.py ingest          # embeds the 9 synthetic documents into index/
```

## Use

```bash
python cli.py ask "Is CHF supported for P-102 on the 2026-03-14 visit?"
python cli.py ask "Can COPD be coded for P-104?" --json
python cli.py ask "What is the first-line treatment for lupus?"          # refusal path
python cli.py ask "Is CHF supported for P-102?" --fault-malformed         # demo: repair loop
python cli.py ask "Is CHF supported for P-102?" --fault-tool-timeout      # demo: tool timeout handling
python cli.py ask "Is CHF supported for P-102?" --prompt v1               # compare prompt versions
python cli.py eval --prompt v2                                            # 10-case eval + LLM judge
python cli.py serve                                                       # FastAPI on :8000
```

API: `POST /query {"query": "...", "patient_id": "P-102", "dos": "2026-03-14", "prompt_version": "v2"}` → `QueryResponse`
(see `app/schemas.py`), `POST /ingest`, `GET /health`. Interactive docs at `http://127.0.0.1:8000/docs`.

## Tests

```bash
pytest -q            # offline unit + pipeline tests with fake embedder / scripted LLM
pytest -m live -q    # hits the real NVIDIA endpoint (needs NVIDIA_API_KEY)
```

## Layout

```
app/ingest       loader · PHI scrubber · section-aware chunker
app/retrieval    NVIDIA embedder (cached) · BM25 · FAISS store · hybrid retriever + Gate 1
app/agent        NVIDIA chat client (retry/backoff/fallback/rate limit) · tools · parser · agent loop
app/guardrails   grounding verifier · confidence + human review
app/pipeline.py  end-to-end orchestration · app/main.py FastAPI · cli.py
corpus/ data/    synthetic notes + guidelines · mock ICD/HCC table · mock pharmacy claims
prompts/         system_v1.md · system_v2.md · CHANGELOG.md
eval/            cases.yaml · run_eval.py · judge.py · results_*.md
```
