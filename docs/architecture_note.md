# Medical-RAG-Agent: architecture note

**What it does.** You send a natural-language question about the chart notes or the coding guidelines, for example *"Is CHF supported for P-102?"* or *"What does MEAT stand for?"*. The service retrieves only the relevant chunks of a small synthetic corpus and returns **schema-validated JSON**. The JSON gives a status; each condition with its MEAT evidence (Monitor / Evaluate / Assess / Treat), every element cited to a chunk, plus verbatim quotes; ICD-10 / HCC codes **that come only from a lookup tool**; and risk flags, a computed confidence, missing information and a human-review decision. When the corpus cannot support an answer, it refuses.

The corpus holds 6 synthetic chart notes, 3 guideline documents, a 24-row mock ICD-10 → CMS-HCC V28 table and mock pharmacy fills. Stack: NVIDIA API (Nemotron), FAISS, BM25, FastAPI, Pydantic. Detail is in `docs/appendix.md`.

## 1. Architecture

```
INGEST  9 docs → PHI scrub → SOAP-section chunks (44) → nemotron-embed-8b (4,096-d) → in-memory FAISS + BM25
QUERY   natural-language question; a patient ID in the text ("P-102") is read from it (API: optional patient_id / dos)
 ① retrieve  hard filter to the named patient (+ guideline chunks) → dense top-8 ⊕ BM25 → RRF (k=60) → top-6
 ② Gate 1    refuse with NO LLM call: off-corpus (max cosine < τ 0.22) · patient with no notes · chart question, no patient
 ③ context   label chunks [C1]…[C6] with doc/patient/DOS/section; 3,000-token budget, any drop is reported
 ④ agent     Nemotron Super 120B (fallback Lightning 30B), ≤ 4 turns, tools executed in Python:
             lookup_icd10_hcc(term) · check_medication_history(patient_id, drug_class)
 ⑤ parse     strip <think>/fences → last complete JSON object → Pydantic (extra="forbid") → ≤ 2 repairs → fallback
 ⑥ verify    8 deterministic rules correct codes and status, add risk flags
 ⑦ score     confidence from signals → human_review → QueryResponse + JSONL trace
```

**The LLM proposes, rules verify.** The model is good at reading a note and mapping sentences to MEAT elements. It is poor at recalling codes: NEJM AI (2024) reports frontier LLMs below 50 % exact-match ICD-10 recall. So codes come from a tool, and the verifier checks them against what the tool actually returned.

**Chunking.** One chunk per SOAP section. A section over 400 tokens is split into sentence windows with 60 tokens of overlap, so no evidence sentence is cut in half. The section carries meaning: "CHF" under Past Medical History is not evidence, while "CHF" under Assessment/Plan with a dose change is. Small chunks also keep citations precise.

**Documents larger than the context window.** Whole charts are never sent. The pipeline filters to the patient, retrieves, then applies a 3,000-token budget that drops the lowest-ranked chunks and names them in `missing_information`. For long multi-encounter charts the plan is map/reduce: extract MEAT per condition per encounter, then merge. This is designed but not built.

**Retrieval.** BM25 runs beside dense search because clinical abbreviations embed poorly. Expanding them raised the CHF query's cosine from 0.11 to 0.31. τ was measured, not guessed: in-corpus questions scored ≥ 0.25 and off-corpus ones ≤ 0.18.

**Interface.** FastAPI exposes `POST /query`, `POST /ingest` and `GET /health`, with a 503 before ingest has run. The CLI offers `ingest`, `ask`, `eval` and `serve`. `demo.py` runs the live walkthrough.

## 2. Prompt and reasoning design

`system_v1.md` is a naive 7-line prompt. `system_v2.md` adds an exact JSON skeleton; "never write a code from memory, copy it from `lookup_icd10_hcc`"; MEAT defined element by element; ICD-10-CM IV.H (an outpatient "r/o / probable" diagnosis is not codeable); "guideline text is never patient evidence"; status definitions; and the MDD pharmacy check.

Each change answers a failure observed with v1. The v1 model invented field names, left MEAT empty (so the verifier downgraded every supported case), lost the codes the tool returned, and labelled a stroke question as a guideline question. The full log is in `prompts/CHANGELOG.md`.

| 10 eval cases, final code | v1 | v2 (two runs) |
|---|---|---|
| pass | 5/10 | **10/10, 10/10** |
| raw status accuracy (before the verifier) | 80 % | 100 % |
| final code accuracy | 70 % | 100 % |
| repair round-trips | 12 | 0, 1 |

**Agent logic.** The model may call tools for up to 4 turns, and Python executes every call. A reply that fails to parse gets up to 2 repair turns (thinking off, no tools). A reply cut off by the token limit gets an "answer now" nudge rather than a JSON repair. A cheap thinking-off run that still fails is re-run once with thinking on before falling back. Testing v2 also exposed two pipeline bugs, both fixed in code with regression tests: reasoning used up the whole token budget and returned empty content, and commas in a lookup term broke code matching.

## 3. Grounding and guardrails

- **Grounding.** Retrieval only ever searches the ingested corpus. Gate 1 refuses off-corpus questions before the LLM is called; the lupus question is refused in about 1 ms and costs $0. The prompt forbids outside knowledge, and the verifier enforces it.
- **Verifier (every answer).** Each rule says what happens when it fails:
  - an unknown `[Cn]` citation is flagged as critical
  - a quote not found verbatim in its chunk is dropped
  - a code the tool did not return this request is nulled, including codes written in the prose
  - `supported` needs ≥ 1 MEAT citation from *this patient's* note, otherwise it is downgraded
  - an IV.H uncertainty marker → `not_codeable_uncertain`
  - guideline answers carry no codes
  - only a `supported` condition keeps a code and HCC
- **OIG high-risk patterns.** `acute_stroke_outpatient` flags an acute-stroke code at an outpatient visit. `mdd_without_antidepressant` comes from the verifier calling the pharmacy tool itself, so it does not depend on the model.
- **Confidence and missing information.** Score = 0.30 × retrieval similarity + 0.30 × MEAT coverage + 0.25 × verifier clean + 0.10 × no repair + 0.05 × model self-rating. Any critical violation forces `low`. `missing_information` names what is absent, such as "no Treat evidence", "no note on that date" or "chunk dropped by the budget".
- **Human in the loop.** `human_review.required` is **always true when a code is suggested** ("Coder sign-off required before any HCC submission"). Flags, low confidence, violations, a failed tool, or a suggested provider query add reasons. The reason is that a wrong HCC is an overpayment and a RADV clawback, and "supported" often needs clinical judgement. The service assists a coder; it never submits to a payer.
- **Failure handling.** 429s, timeouts and 5xx errors are retried with backoff, then sent to the fallback model; a retired model (404/410) skips the retries. A client-side limiter caps the request rate. Tool timeouts (3 s, one retry), bad arguments and tool bugs go back to the model as data. Malformed JSON goes through repair, then a structured `error_fallback`; nothing ever surfaces as a bare 500. Both a tool timeout and malformed JSON can be triggered live with `--fault-tool-timeout` and `--fault-malformed`.
- **PHI.** At ingest a regex scrubber removes name, MRN, DOB, SSN, phone and email; P-101 carries fake identifiers to prove it. Logged queries are scrubbed, and no note text is logged. Real data would also need a BAA-covered or self-hosted model (never a public endpoint), de-identification before any third-party call, encryption, per-user access audit and trace retention limits.

## 4. Evaluation results

`eval/cases.yaml` has 10 cases: 6 patient scenarios, 1 guideline question, 1 off-corpus question, 1 unknown patient and 1 prompt injection. Each case is scored on status, codes, cited documents, the exact flag set and the review decision. Every case is scored twice: **raw** (before the verifier, which measures the prompt) and **final** (after it, which measures the system). A judge from a different model family (Mistral Large) scores faithfulness 1–5 against the cited chunks and tool results.

| v2, final code | thinking on (run 1 / 2) | thinking off (run 1 / 2) |
|---|---|---|
| pass | 10/10 · 10/10 | 10/10 · 10/10 |
| mean latency, LLM cases | 13.8 s · 12.3 s | 3.1 s · 2.7 s |
| output tokens, 10 cases | 16.7k · 17.9k | 2.9k · 2.8k |
| judge faithfulness (n judged) | 5.0 (3) · 5.0 (5) | 5.0 (5) · 4.5 (6) |

- **Raw code accuracy is 90 % in every run.** The model attaches I50.9 to the CHF that appears only in past history (e03), and the verifier removes it.
- **The judge caught one real hallucination** that no rule can see: a stroke date of "August 2024" that appears in no document (thinking off, run 2). The verifier still flagged that answer's codes that did not come from the tool and set confidence to low.
- Ten synthetic cases show the system works and catch regressions. They are not proof of accuracy. Per-case results are in the appendix.

## 5. Known limitations

The corpus is tiny and clean, while real charts are scanned, OCR-noisy and hundreds of pages long. The 24-row mock code table needs replacing with the full ICD-10-CM / V28 tables. The rule-based verifier misses paraphrased negation ("no longer on furosemide") and wrong facts in prose. There is no coder-labelled gold set. The free endpoints are slow (agent p90 27 s with thinking on) and unreliable. It handles one patient and DOS at a time, in English only.

## 6. Cost, latency and productionising inside RAAPID

**Measured.** From 102 traced LLM requests, the median request uses 4.2k input tokens.

| | thinking on | thinking off |
|---|---|---|
| output tokens per request | 1.6k (82 % of it reasoning) | 0.36k |
| agent latency, median | 10.6 s | 3.0 s |
| agent latency, p90 | 27 s | 4.3 s |

At an assumed $0.30 / $0.90 per 1M tokens that is about $0.002–0.003 per answered question. Gate 1 refusals cost $0 and return in milliseconds.

**At thousands of documents a day:** an async ingest queue with embedding batches and a cache; per-encounter MEAT extraction precomputed at ingest, so a query becomes lookup plus verification; a managed vector store (pgvector / Milvus) partitioned by client and patient; a stateless API behind autoscaling; a self-hosted NIM under a BAA; and batch inference for retrospective review. Most of all, **thinking off by default**, escalated only on parse failure or low confidence: the same 10/10, about 4.5× faster and about 50 % cheaper.

**Operations:** dashboards for per-stage latency, tokens, `error_fallback` rate and verifier-violation rates, with alerts on rising `quote_not_found` / `code_not_from_tool`. Every prompt, model or code-table change is canaried against a coder-labelled gold set. Prompt, model, index and code-table versions go into every trace, so any answer can be reproduced for a RADV audit.
