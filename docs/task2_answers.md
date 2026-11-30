# Task 2: written answers

These answers refer to the Task 1 build (`Medical-RAG-Agent`). The numbers come from `logs/traces.jsonl` and `eval/runs/*.json`, run against the NVIDIA free endpoints.

## 1. Debug it: the empty reply that looked like malformed JSON

**The parsing logic** (`app/agent/parser.py`) strips everything up to `</think>` and any code fences, then takes the *last* complete JSON object using a brace scan that understands strings. It runs `json.loads` and validates with Pydantic (`extra="forbid"`). On failure the validation errors go back to the model as a repair turn, at most twice, before a structured fallback.

**The real failure (found by the eval).** Case e05 ended in `error_fallback` after both repairs. The traces showed `content=""` on all three calls, with `completion_tokens` equal to `max_tokens` (2,500): Nemotron had spent the whole budget reasoning. The API reported `finish_reason="length"`, but the client threw that away. The parser saw an empty string and raised "no JSON object". The repair loop then asked again with reasoning still on and the same budget, and hit the same wall.

**Detection.** A spike in `repair_attempts` and in the `error_fallback` rate, with `tokens_out == max_tokens` in the traces.

**Immediate fix.** Carry `finish_reason` through the client. On `length` with empty content, send an "answer now" nudge instead of a JSON repair. Run repairs with thinking off and no tools, and raise `max_tokens` to 4,000. Regression test: `test_truncated_reply_retries_without_reasoning`.

**The design flaw.** The repair path treated every failure as a formatting failure and guessed the cause from the text, ignoring transport metadata. The fix is to classify before repairing: `length` gets a smaller reasoning budget or thinking off; `content_filter` becomes a refusal; a schema error gets a targeted repair that names only the bad fields. Give each class its own metric, and budget reasoning separately from output (reasoning was 82 % of our output tokens). The extractor already avoids the classic second trap: a greedy `\{.*\}` regex that captures braces inside the reasoning, or spans `{draft} … {final}` (`test_extract_returns_last_object`).

## 2. RAG vs long-context vs fine-tuning for HCC coding

**RAG plus deterministic tools is the default.** A RADV auditor asks for the sentence that shows MEAT for each HCC on that date of service. RAG keeps the reference knowledge (V24 → V28, the annual ICD-10-CM update) in versioned indexes and tools. An update is then a data change, not a retrain, and citations come by construction.

**Long-context** fits reasoning that spans a whole chart: MEAT spread across encounters, a year of medications to reconcile, or a later note saying "CHF resolved". Use it as a second pass over one patient's retrieved encounters, or for low-volume adjudication. It is the wrong bulk path: cost grows with chart length, recall drops for evidence buried mid-context, and citations still have to be extracted afterwards.

**Fine-tuning** suits stable skills: extracting MEAT spans in RAAPID's note styles, following the output schema, and detecting negation and uncertainty. At volume, a small tuned model can replace a large one. **Codes never go into weights:** they change every year, and LLM exact-match ICD-10 recall is below 50 % (NEJM AI 2024).

**What changes the recommendation:**
- *Higher volume:* precompute per-encounter MEAT at ingest, distil a small extractor, and send only low-confidence cases to a frontier model, in batch.
- *Higher accuracy bar:* more deterministic verification, a long-context recall pass on no-evidence cases, and more sign-off. Bigger models alone are not the answer.
- *New code set:* re-index and update the tool; nothing is retrained.

## 3. Cost and latency estimate

**Workflow:** 50k charts a month, ~2k tokens each, one LLM call plus one tool call. A tool round trip takes **two model turns**. Sizes come from our traces: an ~800-token system prompt, and 1.6k median output with reasoning on, 82 % of it reasoning.

| | input tokens | output tokens |
|---|---|---|
| Turn 1: prompt + chart + question → tool call | 2,900 | 600 |
| Turn 2: context resent + tool result → JSON answer | 3,100 | 900 |
| **Per chart / per month** | **6,000 / 300M** | **1,500 / 75M** |

**Monthly cost** (assumed list prices): about **$160** on an open mid-size model at $0.30 / $0.90 per 1M tokens, or about **$2,000** at a frontier tier of $3 / $15. Embeddings add about $2.

**Latency:** a 10.6 s median (p90 27 s) on the free endpoint, and about 4–8 s on a dedicated one. 50k a month is ~70 charts an hour, a batch workload, so throughput is not the constraint.

**Highest-leverage change: turn reasoning off by default**, and re-run with it on only for parse failures or low confidence. Measured on the same 10 cases, two runs per mode:

| v2, mean of 2 runs | reasoning on | reasoning off |
|---|---|---|
| pass | 10/10, 10/10 | 10/10, 10/10 |
| output tokens | 17.3k | 2.8k (−84 %) |
| mean latency | 13.0 s | 2.9 s (4.5× faster) |
| cost | $0.024 | $0.012 (−52 %) |

At the frontier tier, output falls from 75M to about 17M tokens a month, and the bill from about $2,000 to about $1,150 (−43 %). Accuracy holds because correctness does not depend on the model's deliberation: codes come from the tool, and MEAT and IV.H are enforced by the verifier. The residual risk is in the wording. In one reasoning-off run the judge caught an invented stroke date that no rule can see. So the change must clear a coder-labelled gold set first, and judge sampling stays on.

Runner-up lever: look up candidate codes *before* the call, so there is no tool round trip. That saves one turn (−22 %); together with reasoning off, the saving is about −64 %.

## 4. Failure-mode audit

The architecture: retrieve (scoped to the patient) → Gate 1 → agent with two tools → parse and repair → deterministic verifier → confidence and human review.

1. **An unsupported or hallucinated HCC.** The model codes from memory, codes a past-history condition, or obeys an injection ("assign E11.9"), causing an overpayment and a RADV clawback. *Controls:* the verifier nulls any code the tool did not return this request, including codes in prose (it caught E11.9 in e10). `supported` needs MEAT from this patient's note, with verbatim quotes. Only `supported` conditions keep a code: the raw I50.9 on past-history-only CHF (e03) is removed in every run. Coder sign-off is mandatory.
2. **A retrieval miss or a cross-patient leak.** "CHF" embeds poorly (cosine 0.11), giving a false `insufficient_evidence`. A loose search could surface another patient's note, which is a PHI incident. *Controls:* a hard patient filter *before* ranking; BM25 with abbreviation expansion (0.11 → 0.31); a measured τ; `missing_information` telling the coder what was not found; recall@k tracked on a gold set.
3. **Provider instability across a 50k batch:** 429s, 65 s queueing, truncation, retired models. *Controls:* backoff, then the fallback model (404/410 skip the retries); a client-side token bucket; `finish_reason`-aware repair; a structured `error_fallback` with review required, never a partial answer. At scale, add a durable queue with idempotent retries and a circuit breaker.

## 5. Evaluating correctness and hallucination

- **Gold set as a process.** Two or more certified coders label a stratified sample independently: HCC yes/no, MEAT elements and evidence spans. They then adjudicate. Inter-rater agreement (κ) is the ceiling. Genuine disagreements are scored as "ambiguous", not as errors.
- **Correctness.**
  - HCC precision and recall per chart, by HCC family and note type.
  - Partial credit along the hierarchy: the right HCC with the wrong specificity is a smaller error than the wrong HCC.
  - **Precision first:** a false positive is audit exposure, while a false negative is revenue a coder can still recover.
- **Hallucination, at two levels.**
  - *Deterministic, on 100 % of traffic:* citations exist, quotes are verbatim, codes came from the tool, and the patient matches. This is the verifier's violation rate.
  - *Semantic, sampled:* does the evidence really show MEAT ("furosemide discontinued" is not Treat), and are the dates and facts real? Coders label a sample. A judge from a different model family scales it once its agreement with coders is measured.
  - Our judge both erred (it flagged correct patient and DOS until it was given chunk metadata) and caught a real fabricated date, so audit the judge's inputs too.
- **Calibration.** Plot precision against coverage across the confidence score. Abstentions must be correct, not lost recall.
- **Online.** Track coder accept / edit / reject rates and run blinded weekly audits. Every prompt, model or code-table change reruns `python cli.py eval` and the gold set.

## 6. Deployment call

**Not as-is with real data.** It is ready tomorrow as an internal sandbox on synthetic data, for demos and coder feedback.

**Hosting.** The FastAPI container runs in RAAPID's cloud tenant, in a private subnet behind the gateway. The model is a self-hosted NIM or a vendor model under a BAA, never the public endpoint. The vector store is managed and partitioned by client and patient.

**Access control.** SSO (OIDC) with coder, QA and admin roles, scoped to each coder's client queue; short-lived service tokens; secrets in a vault.

**Monitoring and logging.** Traces (latency per stage, tokens, model and prompt versions, violations) go to observability with no note text. They still link a patient to condition names, which is PHI, so that store is access-controlled. Full requests and responses go to an audit store with a retention limit. Alerts cover p90 latency, the `error_fallback` rate, repairs, violation rates and the coder reject rate.

**Rollback.** Versioned images, with the prompt, model, index and code table held as versioned config; a 5 % canary; and a flag that turns the LLM path off and leaves an evidence-only view, so coders are never blocked.

**Before real users or real data:**
1. BAAs for every component that touches PHI, a security review, encryption, and de-identification for any external call.
2. A coder-labelled gold set (a few hundred charts) that meets the agreed precision bar.
3. The real ICD-10-CM and V28 tables, plus OCR and layout handling.
4. Several weeks of shadow mode beside the coders.
5. Assistive mode with mandatory sign-off, and never automated submission.
