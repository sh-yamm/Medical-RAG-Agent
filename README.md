# Medical-RAG-Agent

**A grounded GenAI micro-service for HCC risk-adjustment chart review.** Ask whether a diagnosis is supported in a patient's
note; get back schema-validated JSON with **MEAT evidence** (Monitor / Evaluate / Assess / Treat), **inline citations** to the
exact chunk, **ICD-10/HCC codes that come only from a lookup tool**, a computed **confidence**, **missing-information** list and
a **human-review** signal. When the corpus can't support an answer, it **refuses instead of guessing**.

> All documents, codes, HCC labels and pharmacy data are **synthetic / mock**. No real PHI. HCC labels are illustrative, not CMS data.

**Input is just a natural-language question.** If it names a patient the way the notes do ("P-102"), that ID is read from
the text and retrieval is restricted to that patient's note, so one patient's evidence never appears in another's answer.
Questions about the coding rules ("What does MEAT stand for?") need no patient at all.

## Submission deliverables (RAAPID Applied AI Engineer take-home)

| Deliverable | Where |
|---|---|
| Task 1 code / repository | this repo |
| Task 1 architecture note (2 pages) | [docs/architecture_note.md](docs/architecture_note.md) · [PDF](deliverables/Task1_Architecture_Note.pdf) |
| Task 2 written answers (2 pages) | [docs/task2_answers.md](docs/task2_answers.md) · [PDF](deliverables/Task2_Written_Answers.pdf) |
| Supporting notes (optional): eval results, live run | [docs/appendix.md](docs/appendix.md) · [docs/live_run_transcript.txt](docs/live_run_transcript.txt) · [eval/](eval/) |
| Prompt versions v1 → v2 and why | [prompts/system_v1.md](prompts/system_v1.md) · [prompts/system_v2.md](prompts/system_v2.md) · [prompts/CHANGELOG.md](prompts/CHANGELOG.md) |
| Walkthrough video (5–10 min) | [deliverables/Walkthrough_Video.mp4](deliverables/Walkthrough_Video.mp4): 7-min narrated walkthrough; rerun the live part with `python demo.py --pause` ([run sheet](docs/demo_script.md)) |

PDFs are rebuilt from the markdown with `python scripts/build_pdfs.py`.

## How it works

```
INGEST  corpus/*.md ─► PHI scrub ─► SOAP-section chunker ─► nemotron-3.5-embed-8b ─► FAISS (cosine) + BM25
QUERY   question ─► hybrid retrieval (dense ⊕ BM25, RRF) scoped to the named patient + guidelines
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
python demo.py                                                            # the whole live walkthrough, 10 steps
python cli.py ask "Is CHF supported for P-102 on the 2026-03-14 visit?"
python cli.py ask "Can COPD be coded for P-104?" --json
python cli.py ask "What is the first-line treatment for lupus?"          # refusal path
python cli.py ask "Is CHF supported for P-102?" --fault-malformed         # demo: repair loop
python cli.py ask "Is CHF supported for P-102?" --fault-tool-timeout      # demo: tool timeout handling
python cli.py ask "Is CHF supported for P-102?" --prompt v1               # compare prompt versions
python cli.py eval --prompt v2                                            # 10-case eval + LLM judge
python cli.py serve                                                       # FastAPI on :8000
```

API: `POST /query {"query": "Is CHF supported for P-102?"}` → `QueryResponse` (see `app/schemas.py`). Optional fields for
callers that already know them: `patient_id`, `dos` (date of service), `prompt_version` (`v1` | `v2`), `POST /ingest`, `GET /health`. Interactive docs at `http://127.0.0.1:8000/docs`.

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
