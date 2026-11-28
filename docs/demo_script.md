# Walkthrough video — run sheet (≈8 minutes)

Before recording: `python cli.py ingest` once (so the index exists), widen the terminal (`COLUMNS=150`), open
`docs/architecture_note.md` and `app/guardrails/verifier.py` in the editor.

| # | Time | Show | Command / file | What to say |
|---|---|---|---|---|
| 1 | 0:00–0:45 | Problem + architecture diagram | `README.md` | Risk-adjustment chart review; the model may only *propose*, deterministic rules *verify*. Codes come from a tool because LLMs recall ICD-10 poorly. |
| 2 | 0:45–1:30 | Corpus + chunking | `corpus/notes/P-102.md`, `app/ingest/chunker.py` | SOAP-section chunks: MEAT evidence is sentence-level and the section changes meaning (A/P vs PMH). PHI scrub runs before embedding. |
| 3 | 1:30–2:45 | **Supported** case end-to-end | `python cli.py ask "Is CHF supported for P-102 on the 2026-03-14 visit?"` | Tool call to `lookup_icd10_hcc`, 4/4 MEAT with citations to chunk ids, verifier passed, confidence from signals, human review always required for a code. Show `--json` once. |
| 4 | 2:45–3:30 | **Refusal** (no LLM call) | `python cli.py ask "What is the first-line treatment for lupus?"` and `... "Is CHF supported for P-999?"` | Gate 1 refuses before the LLM: off-corpus (similarity 0.13 < 0.22) and unknown patient. Cost $0, no hallucination possible. |
| 5 | 3:30–4:15 | **Uncertain diagnosis** | `python cli.py ask "Can COPD be coded for P-104?"` | "r/o COPD" in an outpatient note → `not_codeable_uncertain`, code nulled (ICD-10-CM IV.H). |
| 6 | 4:15–5:00 | **High-risk flag via tool** | `python cli.py ask "Is major depressive disorder supported for P-106?"` | Pharmacy tool shows no antidepressant fill → `mdd_without_antidepressant`; the verifier calls the tool itself if the model didn't. |
| 7 | 5:00–5:45 | **Failure handling** | `... --fault-malformed` then `... --fault-tool-timeout` | Truncated JSON → repair loop (repairs: 1). Tool hangs → timeout + retry, error returned to the model as data, confidence drops. |
| 8 | 5:45–6:45 | **Prompt v1 → v2** | `prompts/CHANGELOG.md`, `eval/results_v1.md` vs `eval/results_v2.md` | Observed v1 failures (invented field names, empty MEAT, null codes) → exact changes → measured effect. |
| 9 | 6:45–7:30 | **Eval** | `python cli.py eval --prompt v2 --no-judge` (or show results file) | 10 cases, raw vs final columns show prompt quality vs verifier value; LLM judge from a different model family. |
| 10 | 7:30–8:15 | Production view | `docs/architecture_note.md` (HITL, PHI, cost, scale) | Where humans stay in the loop, PHI handling, cost per chart, what must exist before real data. |
