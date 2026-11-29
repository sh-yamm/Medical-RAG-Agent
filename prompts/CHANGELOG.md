# System prompt changelog

Both versions are kept and selectable (`--prompt v1|v2`, `"prompt_version"` in the API) so the difference can be
re-measured at any time with `python cli.py eval --prompt v1` / `--prompt v2`.
Generator for all runs: `nvidia/nemotron-3.5-super-vl-120b-a12b`. Same corpus, retrieval, tools and verifier.

## v1 — naive baseline

Seven lines: "answer from the CONTEXT, cite [Cn], you can use tools, if the answer isn't there say so, return JSON with keys
status, answer, conditions, citations, missing_information, self_confidence."

### What actually happened (eval/results_v1.md)

| Observed failure | Evidence |
|---|---|
| **Model invented the nested schema.** Every LLM answer failed validation on the first attempt (9 repairs across 7 LLM cases). | First reply for "Is CHF supported for P-102?": `conditions[0]` had `icd10` (not `icd10_code`), copied the tool's `is_payment_hcc`, no `status`; `missing_information: null`; `self_confidence: 0.98`. |
| **MEAT never populated.** Repaired answers had empty `meat` lists, so the verifier (correctly) downgraded `supported` → `insufficient_evidence` with `no_patient_meat_evidence`. | e01, e02, e06 raw `supported`, final `insufficient_evidence`. |
| **Codes lost.** The tool was called and returned I50.22, but the code sat in the invented `icd10` field; after repair the field was dropped, so final codes were `null`. | e01, e02, e06 `codes [None]`. |
| **Status semantics unclear.** A patient question about an acute stroke came back as `guideline_answer`. | e05 raw + final `guideline_answer`. |

First run: **6/10 pass**, raw status accuracy 90 %, final 60 %, code accuracy 70 %, 9 repairs.

Re-run on the final code (`eval/results_v1.json`): **5/10 pass**, raw status 80 %, final 50 %, code 70 %, 12 repairs. e03 now ends in
`error_fallback` because two repairs could not produce valid JSON. The failure pattern is the same; v1's schema problems are not
deterministic.

## v2 — what changed and why

| Change | Fixes |
|---|---|
| Exact JSON skeleton with every nested key, allowed enum values, and "ONLY one JSON object, no prose, no fences". | Invented field names, `null` lists, numeric confidence → schema failures. |
| "Never write an ICD-10 code from memory; call `lookup_icd10_hcc` and copy a returned code exactly" + `hcc_v28` copied from the tool. | Lost / renamed codes. |
| MEAT defined element by element, with the instruction to list chunk labels per element; PMH-only conditions are `insufficient_evidence`. | Empty MEAT → downgrades. |
| Status definitions, "put the condition asked about FIRST", explicit `refused` and `guideline_answer` criteria. | e05 mislabelled as `guideline_answer`. |
| Guideline chunks are never patient evidence; verbatim quotes; outpatient uncertain-diagnosis rule (IV.H). | Pre-empts verifier corrections so the *raw* answer is already right. |
| For MDD, call `check_medication_history`. | Treatment evidence comes from data, not inference. |

### Effect (eval/results_v2.md)

Final code, two runs with reasoning on (`eval/runs/v2_reasoning-on_run{1,2}.json`):

- **10/10 pass in both runs.**
- Raw and final status accuracy 100 %.
- Final code accuracy 100 %. Raw code accuracy is 90 %: the model still attaches I50.9 to past-history-only CHF (e03), and the verifier removes it.
- 0 and 1 repairs (v1: 9–12).
- Judge faithfulness 5.0 in both runs (n = 3 and 5).
- 27.2k / 28.9k input and 16.7k / 17.9k output tokens for the 10 cases.

With reasoning off (`--no-reasoning`), both runs also pass 10/10, with about 2.8k output tokens.

### Not a prompt problem: two pipeline bugs found while evaluating v2

The first v2 run scored 8/10. The two failures were not fixed in the prompt:

1. **Reasoning exhausted the token budget** (e05): the model "thought" for 2,500 tokens three times and returned empty content
   (`finish_reason=length`). Fix in code: carry `finish_reason`, send a "you were cut off" nudge, run repairs with thinking
   disabled (`enable_thinking=false`), raise `llm_max_tokens` to 4,000.
2. **Tool lookup missed F33.1** (e06): the model passed "major depressive disorder, recurrent, moderate"; the matcher compared
   raw substrings and the commas broke it. Fix: punctuation-normalised matching.

Both have regression tests (`test_truncated_reply_retries_without_reasoning`, `test_lookup_ignores_punctuation`).
