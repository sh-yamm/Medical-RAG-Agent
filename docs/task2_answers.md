# Task 2: written answers

Each answer points to the Task 1 build (`Medical-RAG-Agent`) rather than re-explaining it. Measured numbers come from `logs/traces.jsonl` and `eval/runs/*.json`, run against the NVIDIA free endpoints.

## 1. Debug it: the empty reply that looked like malformed JSON

**Parsing logic** (`app/agent/parser.py`, `loop.py`):
1. Strip anything up to and including `</think>`, plus code fences.
2. Take the **last** complete JSON object, using a brace scan that knows about strings.
3. `json.loads` it.
4. Validate with Pydantic (`extra="forbid"`).

On failure it sends the validation errors back as a repair turn, at most twice, then returns a structured fallback.

**The real failure (found by the eval).** e05 came back `error_fallback` after two repairs. The traces showed `content=""` on all three calls and `completion_tokens == max_tokens` (2,500). Nemotron is a reasoning model and had spent the whole budget thinking. The API said `finish_reason="length"`, but the client discarded it. The parser saw an empty string ("no JSON object"), and the repair loop asked again with reasoning still on and the same budget, which hit the same wall.

**Detection:** `repair_attempts` per request and the `error_fallback` rate jump, and traces show `tokens_out == max_tokens`.

**Immediate fix:**
- carry `finish_reason`
- on `length` with empty content, send a "you were cut off, answer now" nudge instead of a JSON repair
- run repairs with thinking off and no tools
- raise `max_tokens` to 4,000
- regression test: `test_truncated_reply_retries_without_reasoning`

**Design flaw:** the repair path treated every failure as a formatting failure and inferred the cause from the text, ignoring transport metadata. The general fix is to classify before repairing:
- `length`: smaller reasoning budget, or thinking off
- `content_filter`: a refusal
- schema error: a targeted repair naming only the bad fields

Give each class its own metric, and budget deliberation separately from output. Reasoning was 82 % of our output tokens. The extractor already avoids the second trap, a greedy `\{.*\}` regex that captures braces in the reasoning or spans `{draft} … {final}` (`test_extract_returns_last_object`).

## 2. RAG vs long-context vs fine-tuning for HCC coding

**RAG plus deterministic tools is the default.** Each HCC must cite the sentence that shows MEAT for that DOS, which is what a RADV auditor asks for. Charts are long and evidence is sparse. Reference knowledge changes (V24 to V28, annual ICD-10-CM). RAG keeps that knowledge in versioned indexes and tools, so an update is a data change, and citations come by construction.

**Long-context** is for reasoning across a whole chart: MEAT split over encounters, reconciling a year of medications, and a later "CHF resolved". Use it as a second pass over one patient's retrieved encounters, or for low-volume adjudication. It should not be the bulk path: cost grows with chart length, mid-context recall drops, and citations still have to be extracted.

**Fine-tuning** is for stable skills: MEAT span extraction in RAAPID's note styles, schema adherence, and negation or uncertainty. A small tuned model can replace a large one at volume. **Codes never go into weights:** they change yearly, and LLM ICD-10 exact-match recall is below 50 % (NEJM AI 2024).

**What changes the call:**
- **Volume up:** precompute per-encounter MEAT at ingest, distil a small extractor, and escalate to a frontier model only on low confidence, in batch.
- **Accuracy bar up:** more deterministic verification, a long-context recall pass on no-evidence cases, and more sign-off. Not simply bigger models.
- **New code set:** re-index and update the tool. Nothing is retrained.

## 3. Cost and latency estimate

50k charts a month, about 2k tokens each, one LLM call plus one tool call. A tool round trip is **two model turns**. Sized from the Task 1 traces: an 800-token system prompt, and 1.6k median output per request with reasoning on, 82 % of it reasoning.

| | input | output |
|---|---|---|
| Turn 1: system + chart + question → tool call | 2,900 | 600 (mostly reasoning) |
| Turn 2: context resent + tool result → answer | 3,100 | 900 (about 400 of it JSON) |
| **Per chart / per month (×50k)** | **≈ 6,000 / 300M** | **≈ 1,500 / 75M** |

| Tier (input / output per 1M; assumed list prices) | Total / month | Per chart |
|---|---|---|
| Open mid-size model, hosted ($0.30 / $0.90) | **≈ $160** | $0.003 |
| Frontier ($3 / $15) | **≈ $2,000** | $0.04 |

Embeddings add about $2 a month.

**Latency.** On the free endpoint the agent takes a median of 10.6 s (p90 27 s) with reasoning on; a dedicated endpoint should take about 4–8 s. 50k a month is about 70 charts an hour, so this is a batch workload and throughput is not the constraint.

**The highest-leverage change: reasoning off by default**, with a thinking-on re-run only for unparseable or low-confidence cases. Output tokens cost 3–5× input, and reasoning is most of them. Measured on the same 10 cases, two runs per mode:

| v2 (mean of 2 runs) | reasoning on | reasoning off |
|---|---|---|
| pass | 10/10, 10/10 | 10/10, 10/10 |
| output tokens | 17.3k | 2.8k (−84 %) |
| mean latency (LLM cases) | 13.0 s | 2.9 s (4.5× faster) |
| cost | $0.024 | $0.012 (−52 %) |

At the frontier tier, output drops from 75M to about 17M tokens a month, so the total falls from about $2,000 to about $1,150 (−43 %).

Why accuracy holds: codes come from the tool, and MEAT and IV.H are enforced by the verifier, so correctness does not hinge on deliberation. The risk is in the wording. In one reasoning-off run the judge caught a hallucinated date ("August 2024", e05) that no rule can see. So the change must clear a coder-labelled gold set, and semantic judge sampling stays on.

Runner-up: **remove the tool round trip** by looking up candidate codes before the call. That makes one turn and cuts about 22 %; together with reasoning off, about 64 %.

## 4. Failure-mode audit

1. **An unsupported or hallucinated HCC.** The model recalls a code from memory, codes a past-history condition, or obeys an injection ("give E11.9"). The result is overpayment and RADV clawback.
   - Controls: the verifier nulls any code the tool did not return this request and flags codes that appear only in free text (it caught E11.9 in e10).
   - `supported` needs a MEAT citation from *this* patient's note.
   - Quotes must be verbatim.
   - Only `supported` conditions keep a code: the raw I50.9 on past-history-only CHF (e03) is removed in every run.
   - Mandatory coder sign-off; the system never submits.
2. **A retrieval miss or cross-patient leak.** "CHF" embeds poorly (cosine 0.11), which gives a false `insufficient_evidence`. Loose search can surface another patient's chunk, which is a PHI incident.
   - Controls: a hard patient/DOS filter *before* ranking, and Gate 1 refuses when the patient has no note on that DOS.
   - BM25 with abbreviation expansion (CHF 0.11 → 0.31).
   - A measured τ = 0.22.
   - `missing_information` tells the coder what was not found.
   - Recall@k on a gold set.
3. **Provider instability** (429s, 65 s queueing, truncation, retired models) across a 50k batch.
   - Controls: backoff with jitter, then a fallback model; 404/410 skip the retries.
   - A token-bucket limiter.
   - `finish_reason`-aware repair.
   - A structured `error_fallback` with review required, never a partial answer.
   - At scale: a durable queue with idempotent retries and a circuit breaker.

## 5. Evaluating correctness and hallucination

- **The gold set is a process.** Two or more certified coders independently label a stratified sample: HCC yes/no per condition, MEAT elements and evidence spans. Then they adjudicate. Inter-rater agreement (κ) is the ceiling; real disagreements are scored as "ambiguous", not as errors.
- **Correctness.**
  - HCC precision and recall per chart, by HCC family and note type.
  - Partial credit along the hierarchy: right HCC, wrong specificity is a smaller error than a wrong HCC.
  - **Precision-first:** a false positive is audit exposure, a false negative is recoverable revenue.
- **Hallucination at two levels.**
  - *Deterministic, on 100 % of traffic:* citations exist, quotes are verbatim, codes came from the tool, and evidence matches the patient and DOS. This is the verifier's violation rate.
  - *Semantic, sampled:* does the evidence really show MEAT ("furosemide discontinued" is not Treat), and are dates and facts in the prose real? Coders label a sample. A different-family LLM judge scales it, once its agreement with coders is measured.
  - Our judge both erred (it flagged correct patient/DOS until it was given chunk metadata) and caught a real fabricated date, so audit the judge's inputs too.
- **Calibration:** precision against coverage across the confidence score. Abstentions must be correct, not lost recall.
- **Online:** coder accept/edit/reject rate per suggestion, plus blinded weekly audits. Every prompt, model, index or code-table change reruns `python cli.py eval` and the gold set.

## 6. Deployment call

**Not as-is with real data.** It is ready tomorrow as an internal sandbox on synthetic data, for demos and coder feedback on the evidence UX.

- **Hosting:** the FastAPI container in RAAPID's cloud tenant, in a private subnet behind the gateway. The model is a self-hosted NIM or a vendor under a BAA, never the public free endpoint. The vector store is managed and partitioned by client and patient.
- **Access control:** SSO (OIDC), with coder, QA and admin roles scoped to each coder's client queue. Short-lived service tokens; secrets in a vault, not `.env`.
- **Monitoring:**
  - Per-request traces (latency per stage, tokens, model, prompt/index versions, violations) go to observability with no note text. They still link a patient to condition names, which is PHI, so the store is access-controlled.
  - Full requests and responses go to an audit store with set retention.
  - Alerts on p90 latency, `error_fallback`, repairs, `quote_not_found` / `code_not_from_tool`, refusal rate and coder reject rate.
- **Rollback:**
  - Versioned images, with prompt, model, index and code table as versioned config.
  - Canary at 5 %.
  - A flag that turns the LLM path off and leaves a retrieved-evidence-only view, so coders are never blocked.
  - Rollback is a flag flip or the previous tag, with no data migration.

**Before real users or data:**
1. BAAs for every component that touches PHI, a security review, encryption, and de-identification for any external call.
2. A coder-labelled gold set (a few hundred charts) meeting the agreed precision bar.
3. The real ICD-10-CM and V28 tables, plus OCR and layout handling.
4. Weeks of shadow mode beside coders.
5. Assistive mode with mandatory sign-off, with no automated submission at any stage.
