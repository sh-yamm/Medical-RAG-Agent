# Task 2: written answers

Each answer points to the Task 1 build (`Medical-RAG-Agent`) rather than re-explaining it. Measured numbers come from `logs/traces.jsonl` and `eval/results_*.json` and were run against the NVIDIA free endpoints.

## 1. Debug it: the empty reply that looked like malformed JSON

**The parsing logic** (`app/agent/parser.py`, `app/agent/loop.py`) works in four steps:
1. Strip the model's reasoning: anything up to and including a closing `</think>` tag, plus code fences.
2. Pull out the **last** complete JSON object, using a brace scanner that knows about strings.
3. `json.loads` it.
4. Validate it with Pydantic (`extra="forbid"`).

On failure it sends the validation errors back as a "repair" turn, at most twice, then returns a structured fallback.

**The production failure (real, found by the eval).** Case e05 ("acute stroke at an outpatient follow-up") came back `error_fallback`, with three repair attempts logged. The traces showed `content=""` on all three calls and `completion_tokens` equal to `max_tokens` (2,500).

Nemotron is a reasoning model, and it spent the whole output budget thinking before it wrote a single character of the answer. The API reported `finish_reason="length"`, but the client threw that away. The parser saw an empty string and raised "no JSON object". The repair loop then told the model its JSON was malformed and asked again, with reasoning still on and the same budget. Each retry hit the same wall.

**Detection.** In production this would show up as a jump in `repair_attempts` per request and in the `error_fallback` rate on the dashboard, with `tokens_out == max_tokens` in the trace. The fix also logs `finish_reason` explicitly and alerts on `length`.

**The immediate fix:**
- `ChatResult` now carries `finish_reason`.
- When it is `length` and the content is empty, the loop sends a "you were cut off, answer now" nudge instead of a JSON-repair message.
- Repair turns run with `enable_thinking=false` and no tools.
- `llm_max_tokens` went from 2,500 to 4,000.
- The regression test is `test_truncated_reply_retries_without_reasoning`.

**The underlying design flaw.** The repair path treated **every** failure as a formatting failure, and it inferred the cause from the text alone, ignoring metadata the transport already supplied. Truncation, refusal, a tool error and malformed JSON are different failures that need different recoveries. Retrying all of them with the same request wasted tokens and hid the real cause.

The general fix is to classify failures before repairing:
- `length`: retry with a smaller reasoning budget, or with thinking off
- `content_filter`: surface it as a refusal
- a schema error: send a targeted repair naming only the bad fields
- an empty reply after a tool result: re-issue the final turn without tools

Give each class its own metric. And keep the budget for *deliberation* separate from the budget for *output*. On reasoning models they share one `max_tokens`, so measure reasoning tokens (83 % of our output) and size the budget from data.

The same step has a second, latent trap that the design already prevents. A greedy `\{.*\}` regex would capture the braces inside the model's reasoning, or span two objects (`{draft} … {final}`). That is why the extractor scans braces outside strings and takes the *last* complete object (`test_extract_returns_last_object`, `test_extract_handles_braces_in_strings`).

## 2. RAG vs long-context vs fine-tuning for HCC coding

**RAG is the default, plus deterministic tools.** HCC coding is evidence-retrieval with an audit requirement. Every suggested HCC must point to the page and sentence that shows MEAT for that date of service, because that is what a RADV auditor asks for. Charts are long (often hundreds of pages), evidence is sparse, and the reference knowledge changes: CMS-HCC V24 to V28, annual ICD-10-CM updates. RAG keeps that knowledge in versioned indexes and tools, where an update is a data change rather than a retrain. It also gives citations by construction.

**Long-context** pays off when the answer depends on reading across a whole chart:
- MEAT spread over encounters (monitored in one note, treated in another)
- reconciling a medication list over a year
- catching contradictions ("CHF resolved" in a later note)

Use it as a second pass over the retrieved encounters of one patient, or for low-volume, high-value adjudication. Do not use it as the bulk path: cost grows linearly with chart length on every query, recall falls for evidence buried in the middle of a long context, and citations still have to be extracted afterwards.

**Fine-tuning** is for *skills that stay stable*, not for *knowledge that changes*. Good targets:
- extracting MEAT spans in RAAPID's note styles
- schema adherence
- negation and uncertainty detection

Fine-tuning a small model on thousands of coder-labelled examples can replace a large model at volume. **Codes themselves should never be learned into weights.** They change annually, and models recall them poorly (NEJM AI 2024 reported under 50 % exact-match ICD-10 recall).

**What would change the recommendation:**
- **Volume up** (millions of charts): precompute per-encounter MEAT extraction at ingest, distil or fine-tune a small extractor, keep a frontier model only for low-confidence escalation, and use batch inference.
- **Accuracy bar up:** add deterministic verification, a long-context recall pass on low-confidence or no-evidence cases, and more human sign-off. Do not push larger models on their own.
- **New code-set version:** re-index and update the tool. With RAG, nothing is retrained.

## 3. Cost and latency estimate

**Workflow.** 50,000 charts a month, about 2,000 tokens of chart context each, and one LLM call with one tool call. A tool call is a round trip, so it takes **two model turns**.

**Per chart**, sized from the Task 1 traces (v2 system prompt about 800 tokens; measured median output 1.5k tokens per request, of which 73–83 % is reasoning):

| | input tokens | output tokens |
|---|---|---|
| Turn 1: system + chart + question; model emits a tool call | 2,900 | 600 (mostly reasoning) |
| Turn 2: same context resent + tool call + tool result; model emits the answer | 3,100 | 900 (about 400 of it JSON) |
| **Per chart** | **≈ 6,000** | **≈ 1,500** |
| **Per month (×50k)** | **300M** | **75M** |

**Monthly cost** at two stated tiers (list-price assumptions; check them before quoting):

| Tier (input / output per 1M tokens) | Input | Output | **Total / month** | per chart |
|---|---|---|---|---|
| Open mid-size model, hosted ($0.30 / $0.90) | $90 | $68 | **≈ $160** | $0.003 |
| Frontier tier ($3 / $15) | $900 | $1,125 | **≈ $2,000** | $0.04 |

Embeddings are negligible: about 100M tokens at $0.02 per 1M is about $2.

**Latency.**
- Free endpoint: median 12.9 s per chart, p90 34 s. Two turns plus about 1.5k generated tokens.
- Dedicated endpoint: roughly 4–8 s.
- Throughput is not the constraint: 50k a month is about 70 an hour, so ten concurrent workers clear a day's volume in well under an hour. This is a batch workload with no interactive latency requirement.

**The highest-leverage change: turn off model reasoning on the default path**, and escalate only low-confidence cases to reasoning on. Reasoning is 73–83 % of output tokens, and output tokens cost 3–5× input. Measured on the same 10 eval cases:

| v2 | reasoning on | reasoning off |
|---|---|---|
| pass | 10/10 | 10/10 |
| output tokens | 18.0k | 3.0k (−84 %) |
| mean latency (LLM cases) | 13.5 s | 3.1 s (4.4× faster) |
| cost | $0.025 | $0.011 (−54 %) |

At the frontier tier, output drops from 75M to about 15M tokens a month, taking the total from about $2,000 to about $1,100 (−45 %). Latency falls about 4×.

Why "without materially hurting accuracy" is plausible: the parts that decide correctness don't depend on model deliberation. Codes come from the tool, and MEAT and IV.H are enforced by the verifier. The open risk is answer *wording*: the judge scored the reasoning-off answers lower (see `eval/results_v2_no-reasoning.md`). That is why reasoning should come back on when confidence is low, rather than be dropped everywhere, and why the change must clear a coder-labelled gold set before rollout.

The runner-up lever is **deleting the tool round trip**. Look up candidate codes in code *before* the call and inject them as context. That makes one turn instead of two and roughly halves input tokens (−22 % at the frontier tier). Doing both cuts about 64 % of the cost.

## 4. Failure-mode audit

The architecture is the Task 1 pipeline: retrieve (patient/DOS-scoped hybrid) → Gate 1 → agent with two tools → parse and repair → deterministic verifier → confidence and human review.

1. **An unsupported or hallucinated HCC.** The model recalls a code from memory, codes a past-history condition, or follows an injected instruction ("give E11.9"). The consequence is an overpayment and RADV clawback risk.
   - Control: **codes only from the tool, enforced in code.** The verifier nulls any code that the tool did not return in this request, and flags codes that appear only in free text (it caught `E11.9` in the injection case and `I69` in the stroke case).
   - `supported` requires a MEAT citation from *this* patient's chart note, quoted verbatim.
   - Every coded answer gets mandatory **coder sign-off**; the system never submits.

2. **A retrieval miss or cross-patient leak.** Abbreviations embed poorly ("CHF" cosine 0.11), so evidence gets missed and the answer becomes a false `insufficient_evidence`. Worse, a loose similarity search can surface another patient's chunk, which is a PHI incident and wrong evidence.
   - Control: a **hard patient/DOS filter before ranking**; patient chunks are never just re-ranked.
   - BM25 with clinical abbreviation expansion fused with dense retrieval (CHF cosine 0.11 → 0.31).
   - A measured refusal threshold (τ = 0.22).
   - `missing_information` tells the coder what was not found.
   - Recall@k tracked on a gold set.

3. **Provider instability.** 429s, 65 s queueing (measured on the judge), reasoning truncation, and outages in a 50k-chart batch.
   - Control: exponential backoff with jitter (3 tries), then the **fallback model**, plus a client-side **token-bucket rate limiter**.
   - `finish_reason`-aware repair (Q1).
   - A structured `error_fallback` with `human_review.required = true`, never a partial answer.
   - At scale: a durable job queue with idempotent retries and a circuit breaker that pauses the batch rather than burning quota on failures.

## 5. Evaluating correctness and hallucination when "correct" needs judgment

- **The gold set is a process, not a key.** At least two certified coders label the same stratified sample of real or de-identified charts independently: per condition, HCC yes/no, MEAT elements, and the evidence spans. Then they adjudicate. **Inter-rater agreement (κ) is the ceiling**: if coders agree 85 % of the time, a system at 85 % agreement with the adjudicated label is at human level. Keep disagreements as "ambiguous" and score them separately, not as errors.
- **Correctness metrics.**
  - Precision and recall of HCCs per chart against adjudication, reported per HCC family and note type.
  - Partial credit along the hierarchy: right HCC with the wrong ICD specificity is not the same error as a wrong HCC.
  - **Errors weighted asymmetrically.** A false positive creates RADV and audit exposure; a false negative is missed revenue that a coder may still catch. The release bar is precision-first.
- **Hallucination, measured at two levels:**
  - **Deterministic, on 100 % of traffic:** citations exist, quotes are verbatim, codes came from the tool, evidence comes from the right patient and DOS. This is the verifier's violation rate, which is free and continuous.
  - **Semantic, sampled:** does the cited evidence actually support MEAT? For example, "furosemide discontinued" quoted as Treat evidence. Coders label a sample. An LLM judge from a different model family scales this up, but only after its agreement with coder labels has been measured. In Task 1 the judge flagged "P-102 on 2026-03-14" as unsupported until we gave it the chunk metadata, which shows a judge's inputs must be audited too.
- **Calibration and abstention.** Plot precision against coverage across the confidence score. "High confidence" must mean measurably higher precision, and `refused` / `insufficient_evidence` must be correct abstentions, not lost recall.
- **In production:** the coder accept / edit / reject rate per suggestion is the online metric. Run weekly blinded audits of accepted suggestions. Every prompt, model, index or code-table change runs the regression suite (`python cli.py eval`) and must not regress precision on the gold set.

## 6. Deployment call

**Not as-is with real data.** It is ready tomorrow as an **internal sandbox on synthetic data**, for demos and for coders to react to the evidence UX.

**How I would deploy it:**
- **Hosting.** A container image of the FastAPI service on RAAPID's own cloud tenant, in a private subnet behind the API gateway. The model is a **self-hosted NIM, or a vendor under a BAA**, in the same region; the public free endpoint must never be used with PHI. The vector index moves to a managed store, partitioned by client and patient.
- **Access control.** SSO (OIDC) with roles: coder, QA and admin. Access is scoped per client, so a coder can only query patients in their assigned queue. Service-to-service auth uses short-lived tokens, and secrets live in a vault, not `.env`.
- **Monitoring and logging.**
  - The existing per-request trace (trace_id, per-stage latency, tokens, model, prompt/index versions, verifier violations, status) goes to the observability stack, with PHI scrubbed and no note text.
  - The full request and response go to an access-controlled audit store with defined retention.
  - Dashboards and alerts cover p90 latency, error_fallback rate, repairs per request, `quote_not_found` / `code_not_from_tool` rates, refusal rate and coder reject rate.
- **Rollback.**
  - Immutable, versioned images; prompt, model, index and code table are versioned config.
  - Blue/green or canary at 5 % of traffic.
  - A feature flag that turns the LLM path off and falls back to a "retrieved evidence only" view, so coders are never blocked.
  - Rollback means flipping the flag or redeploying the previous tag, with no data migration.

**What must be in place before real users or real data:**
1. A signed **BAA** for every component that sees PHI, plus a security review or penetration test, encryption at rest and in transit, and a de-identification step for any external call.
2. A **coder-labelled gold set**, a few hundred charts across the HCCs that matter, showing precision at or above the agreed bar.
3. The real **ICD-10-CM and CMS-HCC V28 tables** in place of the 24-row mock, plus OCR and layout handling for scanned charts.
4. **Shadow mode** for several weeks: the system runs beside coders without showing suggestions, and we compare the two.
5. Then assistive mode with mandatory sign-off, with **no automated submission at any stage**.
