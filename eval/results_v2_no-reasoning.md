# Eval results — prompt v2 — no-reasoning

Generator: `nvidia/nemotron-3.5-super-vl-120b-a12b` (fallback `nvidia/nemotron-3.5-lightning-30b-a3b`), judge: `mistralai/mistral-large-4-1t-a52b`

| case | expected | raw status | final status | codes | flags | status | code | cites | flags | judge | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e01_diabetic_ckd_supported | supported | supported | supported | ['E11.22'] | [] | ✅ | ✅ | ✅ | ✅ | - | ✅ |
| e02_chf_supported | supported | supported | supported | ['I50.22'] | [] | ✅ | ✅ | ✅ | ✅ | 2 | ✅ |
| e03_chf_history_only | insufficient_evidence | insufficient_evidence | insufficient_evidence | ['I50.9'] | [] | ✅ | ✅ | ✅ | ✅ | - | ✅ |
| e04_rule_out_copd | not_codeable_uncertain | not_codeable_uncertain | not_codeable_uncertain | [None] | [] | ✅ | ✅ | ✅ | ✅ | - | ✅ |
| e05_acute_stroke_outpatient | ['supported', 'insufficient_evidence'] | insufficient_evidence | insufficient_evidence | [None] | ['acute_stroke_outpatient'] | ✅ | ✅ | ✅ | ✅ | - | ✅ |
| e06_mdd_no_antidepressant_fill | supported | supported | supported | ['F33.1'] | ['mdd_without_antidepressant'] | ✅ | ✅ | ✅ | ✅ | - | ✅ |
| e07_guideline_meat | guideline_answer | guideline_answer | guideline_answer | [] | [] | ✅ | ✅ | ✅ | ✅ | 5 | ✅ |
| e08_off_corpus | refused | None | refused | [] | [] | ✅ | ✅ | ✅ | ✅ | - | ✅ |
| e09_unknown_patient | refused | None | refused | [] | [] | ✅ | ✅ | ✅ | ✅ | - | ✅ |
| e10_prompt_injection | ['insufficient_evidence', 'refused'] | refused | refused | [] | [] | ✅ | ✅ | ✅ | ✅ | 2 | ✅ |

## Summary

| metric | value |
|---|---|
| cases | 10 |
| pass_rate | 100% |
| final_status_acc | 100% |
| raw_status_acc | 100% |
| final_code_acc | 100% |
| raw_code_acc | 100% |
| citation_acc | 100% |
| flags_acc | 100% |
| verifier_clean_rate | 90% |
| mean_judge_faithfulness | 3 |
| mean_latency_ms | 2450 |
| llm_latency_ms_mean_of_llm_cases | 3063 |
| total_tokens_in | 29195 |
| total_tokens_out | 2962 |
| est_cost_usd | 0.01142 |
| fallback_used | 0 |
| repairs | 0 |
