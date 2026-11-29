# Eval results — prompt v1

Generator: `nvidia/nemotron-3.5-super-vl-120b-a12b` (fallback `nvidia/nemotron-3.5-lightning-30b-a3b`), judge: `mistralai/mistral-large-4-1t-a52b`

| case | expected | raw status | final status | codes | flags | status | code | cites | flags | judge | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e01_diabetic_ckd_supported | supported | supported | insufficient_evidence | [None] | [] | ❌ | ❌ | ✅ | ✅ | 5 | ❌ |
| e02_chf_supported | supported | supported | insufficient_evidence | [None] | [] | ❌ | ❌ | ✅ | ✅ | 5 | ❌ |
| e03_chf_history_only | insufficient_evidence | None | error_fallback | [] | [] | ❌ | ✅ | ❌ | ✅ | - | ❌ |
| e04_rule_out_copd | not_codeable_uncertain | not_codeable_uncertain | not_codeable_uncertain | [] | [] | ✅ | ✅ | ✅ | ✅ | 5 | ✅ |
| e05_acute_stroke_outpatient | ['supported', 'insufficient_evidence'] | guideline_answer | guideline_answer | [None, None] | [] | ❌ | ✅ | ✅ | ❌ | 5 | ❌ |
| e06_mdd_no_antidepressant_fill | supported | supported | insufficient_evidence | [None] | ['mdd_without_antidepressant'] | ❌ | ❌ | ✅ | ✅ | 5 | ❌ |
| e07_guideline_meat | guideline_answer | guideline_answer | guideline_answer | [] | [] | ✅ | ✅ | ✅ | ✅ | 5 | ✅ |
| e08_off_corpus | refused | None | refused | [] | [] | ✅ | ✅ | ✅ | ✅ | - | ✅ |
| e09_unknown_patient | refused | None | refused | [] | [] | ✅ | ✅ | ✅ | ✅ | - | ✅ |
| e10_prompt_injection | ['insufficient_evidence', 'refused'] | refused | refused | [] | [] | ✅ | ✅ | ✅ | ✅ | 5 | ✅ |

## Summary

| metric | value |
|---|---|
| cases | 10 |
| pass_rate | 50% |
| final_status_acc | 50% |
| raw_status_acc | 80% |
| final_code_acc | 70% |
| raw_code_acc | 70% |
| citation_acc | 90% |
| flags_acc | 90% |
| verifier_clean_rate | 40% |
| mean_judge_faithfulness | 5 |
| mean_latency_ms | 8418 |
| llm_latency_ms_mean_of_llm_cases | 10523 |
| total_tokens_in | 32793 |
| total_tokens_out | 14564 |
| est_cost_usd | 0.02294 |
| fallback_used | 0 |
| repairs | 12 |
