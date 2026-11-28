# MEAT Evidence Assistant Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A grounded RAG micro-service (FastAPI + CLI) that answers HCC/MEAT chart-review questions from a synthetic corpus, calls tools for codes, returns schema-validated JSON, refuses when unsupported, and ships with an eval harness and submission docs.

**Architecture:** Ingest markdown → section chunks → NVIDIA embeddings in FAISS + in-house BM25 (RRF fusion). Query → Gate 1 → tool-calling agent loop (primary/fallback router) → parse + Pydantic + repair → deterministic grounding verifier → confidence → `QueryResponse`. Everything network-facing sits behind protocols so tests run offline with fakes.

**Tech Stack:** Python 3.14, faiss-cpu, numpy, openai SDK (NVIDIA base URL), pydantic 2 + pydantic-settings, FastAPI/uvicorn, typer + rich, PyYAML, pytest.

**Spec:** `docs/superpowers/specs/2026-11-29-meat-evidence-assistant-design.md`

## Global Constraints

- Base URL `https://integrate.api.nvidia.com/v1`; key only from `.env` var `NVIDIA_API_KEY`; `.env` gitignored; `.env.example` has a placeholder.
- Models (config, not code): embed `nvidia/nemotron-3.5-embed-8b` (fallback `nvidia/nemotron-3.5-embed-1b`), LLM primary `nvidia/nemotron-3.5-super-vl-120b-a12b`, fallback `nvidia/nemotron-3.5-lightning-30b-a3b`, judge `mistralai/mistral-large-4-1t-a52b`.
- Embedding calls pass `input_type` = `passage` | `query`; vectors L2-normalized; `faiss.IndexFlatIP`.
- Chunking: ≤400 est. tokens (words × 1.3), 60-token overlap only when a section is split. `chunk_id = f"{doc_id}#{slug(section)}-{n}"`.
- Retrieval: dense top-k 8, BM25 k1 1.5 b 0.75, RRF k 60, final top 6, Gate τ 0.30 on max dense cosine.
- Agent: ≤4 turns, ≤2 repairs, tool timeout 3 s + 1 retry, LLM backoff 3 tries with jitter, then fallback model.
- Response statuses: `supported | insufficient_evidence | not_codeable_uncertain | guideline_answer | refused | error_fallback`; condition statuses: first three only.
- `human_review.required = True` whenever any code is suggested.
- Every mock data file carries "MOCK — not CMS data". No real PHI anywhere.
- No new third-party dependencies.

## Review Focus

1. Model wraps JSON in prose / `<think>` / code fences, or a string value contains `{` or `}` → extractor must scan braces string-aware, not regex-greedy. (Task 6 test `test_extract_handles_braces_in_strings`.)
2. Query names a patient absent from the corpus (P-999) → `refused` at Gate 1 with `missing_information` naming the patient; no LLM call. (Task 4 test `test_gate_unknown_patient`.)
3. Model emits tool arguments that are not valid JSON or miss `term` → tool returns `{"error": ...}` as data; loop continues. (Task 5 test `test_tool_bad_args_returns_error`.)
4. Citation formats like `[C1, C3]` or `[C1][C2]` in `answer` → all ids recognised by the verifier. (Task 8 test `test_citation_extraction_formats`.)
5. Query arrives before an index exists → API returns 503 with an actionable message, CLI tells you to run `ingest`. (Task 10 test `test_query_without_index_503`.)

---

### Task 1: Scaffold, settings, schemas

**Files:**
- Create: `requirements.txt`, `.gitignore`, `.env.example`, `.env`, `pytest.ini`, `app/__init__.py`, `app/config.py`, `app/schemas.py`, `tests/__init__.py`, `tests/test_schemas.py`

**Interfaces:**
- Produces: `Settings` (pydantic-settings, env file `.env`) with fields: `nvidia_api_key: str = ""`, `base_url`, `embed_model`, `embed_fallback_model`, `llm_primary`, `llm_fallback`, `judge_model`, `top_k_dense=8`, `top_k_final=6`, `rrf_k=60`, `gate_tau=0.30`, `max_context_tokens=3000`, `max_agent_turns=4`, `max_repairs=2`, `tool_timeout_s=3.0`, `llm_timeout_s=90.0`, `llm_max_retries=3`, `requests_per_minute=30`, `fault_tool_timeout=False`, `fault_malformed_json=False`, paths `root`, `corpus_dir`, `data_dir`, `index_dir`, `logs_dir`, `prompts_dir`, `pricing: dict[str, tuple[float, float]]` ($/1M in, out). `get_settings() -> Settings` (lru_cache).
- Produces (schemas.py): `ResponseStatus`, `ConditionStatus` (str Enums); `Chunk`; `QueryRequest(query: str (1–1000 chars), patient_id: str|None (pattern `^P-\d{3}$`), dos: date|None, prompt_version: Literal["v1","v2"]="v2")`; `Meat(monitor, evaluate, assess, treat: list[str])`; `EvidenceQuote(citation: str, quote: str)`; `LLMCondition(condition, status: ConditionStatus, icd10_code: str|None, hcc_v28: str|None, meat: Meat, evidence_quotes: list[EvidenceQuote])`; `LLMAnswer(status, answer, conditions: list[LLMCondition], citations: list[str], missing_information: list[str], self_confidence: Literal["high","medium","low"])` — model-produced models use `extra="forbid"`; `Citation(id, chunk_id, doc_id, quote)`; `ToolCallRecord(name, args: dict, status: Literal["ok","error","timeout"], invoked_by: Literal["model","verifier"], latency_ms: int, result: dict)`; `VerifierReport(passed: bool, violations: list[str])`; `Confidence(level, score: float 0–1, reasons)`; `HumanReview(required, reasons)`; `Meta(trace_id, prompt_version, model, fallback_used, tokens_in, tokens_out, reasoning_tokens, latency_ms: dict[str,int], est_cost_usd, repair_attempts, llm_called: bool)`; `QueryResponse(status, answer, conditions: list[LLMCondition], citations: list[Citation], tool_calls, risk_flags: list[str], verifier, confidence, missing_information, human_review, meta)`.

- [ ] **Step 1:** Write `tests/test_schemas.py`: `test_llm_answer_rejects_extra_field` (extra key → `ValidationError`), `test_llm_answer_rejects_unknown_status`, `test_condition_status_excludes_refused` (`LLMCondition(status="refused")` fails), `test_query_request_patient_pattern` (`"P-12"` fails, `"P-102"` ok), `test_settings_defaults` (`gate_tau == 0.30`, `rrf_k == 60`).
- [ ] **Step 2:** `pytest tests/test_schemas.py -q` → FAIL (import error).
- [ ] **Step 3:** Implement config + schemas; `.env` holds the user's key; `.gitignore` covers `.env`, `index/`, `logs/`, `__pycache__/`, `.pytest_cache/`, `cache/`. `pytest.ini` registers marker `live`, default `-m "not live"`.
- [ ] **Step 4:** `pytest tests/test_schemas.py -q` → PASS.

### Task 2: Synthetic corpus and mock data

**Files:**
- Create: `corpus/notes/P-101.md` … `P-106.md`, `corpus/guidelines/G-MEAT.md`, `G-IVH.md`, `G-HIGHRISK.md`, `data/icd10_hcc_mock.csv`, `data/pharmacy_claims_mock.json`

**Interfaces:**
- Produces: frontmatter keys `doc_id, doc_type, patient_id, dos, encounter_type, provider` (guidelines: `doc_id, doc_type: guideline, title`). Notes use headings `## Subjective`, `## Objective`, `## Past Medical History`, `## Medications`, `## Assessment and Plan`. Fake identifiers in P-101 ("Patient: Jordan Mock", "MRN: 000123", phone) to exercise PHI scrub.
- CSV columns: `icd10,description,synonyms,hcc_v28,is_payment_hcc` (synonyms `|`-separated; hcc labels end "(mock)"); rows cover E11.22, N18.31, E11.9, I50.22, I50.9, I11.0, J44.9, R06.09, I63.9, Z86.73, I69.354, F33.1, F32.9, plus fillers (I10, E78.5, E66.9 …) ~25 rows. First line comment `# MOCK — not CMS data`.
- JSON: `{"_note": "MOCK — not CMS data", "fills": {"P-101": [{"drug","drug_class","fill_date"}], …}}`; P-106 has no antidepressant (has e.g. atorvastatin only); P-102 has furosemide (loop_diuretic), carvedilol (beta_blocker).
- Scenarios per spec §6.1 table (P-105 note says "acute stroke" in the assessment at an outpatient follow-up of a 2024 stroke with residual weakness; P-104 "r/o COPD"; P-103 CHF only under Past Medical History).

- [ ] **Step 1:** Write the files. No test of its own; Task 3's loader test covers them.

### Task 3: Ingestion — loader, PHI scrub, chunker

**Files:**
- Create: `app/ingest/__init__.py`, `app/ingest/loader.py`, `app/ingest/phi.py`, `app/ingest/chunker.py`; Test: `tests/test_ingest.py`

**Interfaces:**
- Produces: `Document(doc_id: str, meta: dict, body: str)` (dataclass); `load_corpus(corpus_dir: Path) -> list[Document]` (frontmatter between `---` lines parsed with yaml; sorted by doc_id).
- Produces: `scrub(text: str) -> tuple[str, list[str]]` — replaces matches with `[REDACTED_<TYPE>]`, returns types found. Types: NAME (after `Patient:`/`Name:`), DOB, MRN, PHONE, SSN, EMAIL.
- Produces: `estimate_tokens(text: str) -> int` (= ceil(words × 1.3)); `slug(s) -> str`; `chunk_document(doc: Document, max_tokens=400, overlap=60) -> list[Chunk]` — splits on `## ` headings; text before first heading → section `header`; oversized sections → sentence windows with overlap; skips empty sections; each chunk text prefixed with nothing (metadata lives on `Chunk`).

- [ ] **Step 1:** Tests: `test_load_corpus_reads_all_nine` (9 docs, P-102 meta `encounter_type == "outpatient"`), `test_scrub_redacts_fake_identifiers` (input with `Patient: Jordan Mock`, `MRN: 000123`, `555-201-3344` → none remain, types ⊇ {NAME, MRN, PHONE}), `test_chunk_by_section` (doc with 3 headings → 3 chunks, ids `X#subjective-0`…), `test_long_section_splits_with_overlap` (900-word section → ≥3 chunks, each ≤400 est. tokens, consecutive chunks share text), `test_guideline_chunks_have_no_patient`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** `pytest tests/test_ingest.py -q` → PASS.

### Task 4: Retrieval — embedder, BM25, store, retriever + Gate 1

**Files:**
- Create: `app/retrieval/__init__.py`, `embedder.py`, `bm25.py`, `store.py`, `retriever.py`; Test: `tests/test_retrieval.py`, `tests/fakes.py`

**Interfaces:**
- Produces: `Embedder` Protocol: `embed(texts: list[str], input_type: Literal["query","passage"]) -> np.ndarray` (float32, L2-normalized). `NvidiaEmbedder(settings, cache_dir: Path)` — batches of 32, on-disk JSON cache keyed by sha256(model|input_type|text), falls back to `embed_fallback_model` on error, records `last_latency_ms`.
- Produces: `ABBREV: dict[str, list[str]]` (chf→heart failure, mdd→major depressive disorder, ckd→chronic kidney disease, t2dm/dm2→type 2 diabetes, copd→chronic obstructive pulmonary disease, cva→stroke, hf→heart failure, r/o→rule out); `tokenize(text) -> list[str]` (lowercase alnum tokens + abbreviation expansions); `BM25(corpus_tokens: list[list[str]], k1=1.5, b=0.75)` with `scores(query_tokens) -> np.ndarray`.
- Produces: `IndexStore(chunks: list[Chunk], index: faiss.Index, bm25: BM25)`; `IndexStore.build(chunks, embedder) -> IndexStore`; `.save(dir)` (faiss file + `chunks.json`); `IndexStore.load(dir) -> IndexStore` (raises `FileNotFoundError` if missing).
- Produces: `ScoredChunk(chunk: Chunk, dense: float, rrf: float, label: str)` (label `C1..Cn` assigned in final order); `RetrievalResult(chunks: list[ScoredChunk], max_dense: float, gate_passed: bool, gate_reason: str|None, patient_id: str|None, is_guideline_query: bool, latency_ms: int)`; `resolve_patient(query, explicit) -> str|None` (regex `P-\d{3}`); `retrieve(store, embedder, query, patient_id, dos, settings) -> RetrievalResult`.
- Algorithm (retrieve): dense search over all chunks (k = all, small corpus) and BM25 over all; filter candidates to (chart_note of resolved patient [and DOS if given]) ∪ guidelines; RRF over the two filtered rankings (dense top `top_k_dense`, BM25 top `top_k_dense`); keep `top_k_final`. Gate fails when: patient given but corpus has no chunk for that patient (`reason="unknown_patient"`); no patient and query is not a guideline query — guideline query = top fused chunk is a guideline **and** no patient resolved (`reason="patient_required"`); `max_dense < gate_tau` (`reason="low_similarity"`); no chunks (`reason="empty_retrieval"`).
- `tests/fakes.py`: `FakeEmbedder` (deterministic bag-of-words hashing into 256-d, normalized) — shared by later tasks.

- [ ] **Step 1:** Tests: `test_bm25_ranks_abbreviation_match` (query "CHF" ranks "heart failure" doc first), `test_rrf_merges_rankings`, `test_store_roundtrip` (build/save/load equal chunk ids), `test_retrieve_filters_to_patient` (P-102 query returns no P-101 chart chunks), `test_gate_unknown_patient` (P-999 → gate_passed False, reason "unknown_patient"), `test_gate_low_similarity` (τ=0.99 → "low_similarity"), `test_patient_required_for_coding_query`, `test_labels_sequential` (C1..Cn).
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** `pytest tests/test_retrieval.py -q` → PASS.
- [ ] **Step 5 (live):** `tests/test_live.py::test_live_embed` (`@pytest.mark.live`): embeds 2 texts with the real API, shape (2, 4096).

### Task 5: LLM client and tools

**Files:**
- Create: `app/agent/__init__.py`, `app/agent/llm_client.py`, `app/agent/tools.py`; Test: `tests/test_tools.py`, `tests/test_llm_client.py`

**Interfaces:**
- Produces: `ToolCall(id: str, name: str, arguments: str)`; `Usage(prompt_tokens=0, completion_tokens=0, reasoning_tokens=0)` with `__add__`; `ChatResult(content: str, tool_calls: list[ToolCall], usage: Usage, model: str, latency_ms: int, fallback_used: bool)`; `ChatClient` Protocol `chat(messages: list[dict], tools: list[dict]|None = None, model: str|None = None, temperature: float = 0.0, max_tokens: int = 1500) -> ChatResult`; `LLMUnavailable(Exception)`.
- Produces: `NvidiaChatClient(settings)` — openai SDK client (`base_url`, `api_key`, `timeout=llm_timeout_s`, `max_retries=0`); retry on `RateLimitError`, `APITimeoutError`, `APIConnectionError`, `InternalServerError` with sleep `min(2**attempt + random.uniform(0,1), 10)`; after `llm_max_retries` on primary → same on `llm_fallback` with `fallback_used=True`; raises `LLMUnavailable` when both exhausted. Simple token-bucket limiter from `requests_per_minute`. `model` argument overrides primary (used by judge) without fallback.
- Produces: `TOOL_SPECS: list[dict]` (OpenAI function schemas for `lookup_icd10_hcc(term: str)` and `check_medication_history(patient_id: str, drug_class: str)`; drug_class enum includes `antidepressant`, `loop_diuretic`, `beta_blocker`, `ace_inhibitor`, `biguanide`, `insulin`, `statin`, `any`); `ToolRegistry(data_dir: Path, timeout_s: float, fault_timeout: bool = False)` with `run(name: str, arguments: str, invoked_by: str = "model") -> tuple[dict, ToolCallRecord]` — parses args JSON; unknown tool / bad JSON / missing args → `({"error": ...}, record status "error")`; runs in ThreadPoolExecutor with timeout + 1 retry → `status "timeout"`; `fault_timeout` makes lookup sleep past timeout. `lookup_icd10_hcc` matching: exact code, then case-insensitive substring over description + synonyms, ranked by matched length; ≤5 matches. `codes_returned(records) -> set[str]`.

- [ ] **Step 1:** Tests: `test_lookup_by_synonym` ("chronic systolic heart failure" → I50.22 first), `test_lookup_by_code` ("E11.22"), `test_lookup_no_match_empty`, `test_med_history_no_antidepressant_for_p106` (`fills == []`), `test_tool_bad_args_returns_error` (arguments `"{not json"` → status "error", no raise), `test_tool_timeout_fault` (fault on, timeout 0.2 s → status "timeout"), `test_client_falls_back_on_rate_limit` (inject fake openai client raising `RateLimitError` for primary model → result `fallback_used` True; patch sleep).
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** `pytest tests/test_tools.py tests/test_llm_client.py -q` → PASS.

### Task 6: Parser and repair messages

**Files:**
- Create: `app/agent/parser.py`; Test: `tests/test_parser.py`

**Interfaces:**
- Produces: `strip_reasoning(text: str) -> str` (removes `<think>…</think>`, also an unclosed leading `<think>` up to the first `{`; removes ``` fences); `extract_json_object(text: str) -> str | None` (string/escape-aware brace scanner returning the **last** complete top-level object — reasoning models often draft then finalize); `ParseError(Exception)` with `.errors: list[str]` and `.raw: str`; `parse_answer(text: str) -> LLMAnswer`; `repair_message(error: ParseError) -> dict` (user message: list of errors (≤8, each ≤200 chars) + "Return ONLY the corrected JSON object matching the schema.").

- [ ] **Step 1:** Tests: `test_strip_think_block`, `test_extract_from_prose_and_fences`, `test_extract_handles_braces_in_strings` (`'{"answer": "use {x} [C1]", ...}'`), `test_extract_returns_last_object`, `test_partial_json_raises_parse_error` (truncated → `ParseError` with "no complete JSON object"), `test_extra_field_reported` (errors mention the field name), `test_repair_message_contains_errors`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** `pytest tests/test_parser.py -q` → PASS.

### Task 7: Agent loop

**Files:**
- Create: `app/agent/loop.py`, `app/prompts.py`, `prompts/system_v1.md`, `prompts/system_v2.md` (initial drafts; finalized in Task 11); Test: `tests/test_loop.py` (+ `ScriptedChatClient` in `tests/fakes.py`)

**Interfaces:**
- Consumes: `ChatClient`, `ToolRegistry`, `TOOL_SPECS`, `parse_answer`, `repair_message`, `ScoredChunk`.
- Produces: `load_prompt(prompts_dir: Path, version: str) -> str`; `format_context(chunks: list[ScoredChunk], max_tokens: int) -> tuple[str, list[str]]` (blocks `[C1] (chunk_id=… | doc_type | patient | dos | encounter | section)\n<text>`; drops lowest-ranked when over budget, returns dropped labels); `AgentResult(answer: LLMAnswer|None, raw_text: str, tool_records: list[ToolCallRecord], usage: Usage, model: str, fallback_used: bool, repair_attempts: int, turns: int, error: str|None, latency_ms: int)`; `run_agent(client, tools, system_prompt, context: str, question: str, settings, fault_malformed: bool = False) -> AgentResult`.
- Behavior: user message = context + `QUESTION: …`; loop ≤ `max_agent_turns`: if tool calls → append assistant message (with `tool_calls`) + one `tool` message per call → continue; else parse. Last turn sends `tools=None` and an instruction to answer now. On `ParseError` → append assistant raw + `repair_message`, call again without tools, ≤ `max_repairs`. `fault_malformed` truncates the first final content to half (demo of repair). `LLMUnavailable` → `error="llm_unavailable"`. Parse still failing → `error="output_unparseable"`.

- [ ] **Step 1:** Tests with `ScriptedChatClient` (returns queued `ChatResult`s, records calls): `test_tool_call_then_answer` (1 tool record, answer parsed), `test_repair_after_malformed` (first content truncated, second valid → `repair_attempts == 1`), `test_gives_up_after_two_repairs` (`error == "output_unparseable"`), `test_turn_cap_forces_final_answer` (always tool calls → last call made with `tools=None`), `test_llm_unavailable_sets_error`, `test_format_context_budget_drops_tail`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** `pytest tests/test_loop.py -q` → PASS.

### Task 8: Grounding verifier and confidence

**Files:**
- Create: `app/guardrails/__init__.py`, `verifier.py`, `confidence.py`; Test: `tests/test_verifier.py`, `tests/test_confidence.py`

**Interfaces:**
- Consumes: `LLMAnswer`, `RetrievalResult`, `ToolCallRecord`, `ToolRegistry`, `codes_returned`.
- Produces: `extract_citation_ids(text: str) -> list[str]` (handles `[C1]`, `[C1, C3]`, `[C1][C2]`, `C1`-only in lists); `UNCERTAIN_MARKERS` (`r/o`, `rule out`, `ruled out?` excluded, `probable`, `suspected`, `possible`, `questionable`, `working diagnosis`, `likely`); `VerifyOutcome(answer: LLMAnswer, risk_flags: list[str], violations: list[str], extra_tool_records: list[ToolCallRecord], critical: bool)`; `verify(answer, retrieval, tool_records, tools, patient_id) -> VerifyOutcome` (returns a modified deep copy).
- Rules (in order; violation strings exactly): `unknown_citation:<id>` (drop the id from lists) [critical]; `quote_not_found:<id>` (normalized substring, else `difflib.SequenceMatcher` ratio ≥ 0.9 over sliding windows); `code_not_from_tool:<code>` → null code + hcc [critical]; `no_patient_meat_evidence:<condition>` → supported→insufficient_evidence; `uncertain_diagnosis:<condition>` → not_codeable_uncertain and null code (outpatient chunk containing a marker within the condition's cited chunks); MDD: code startswith F32/F33 → if no `check_medication_history` record with drug_class antidepressant/any → call `tools.run(..., invoked_by="verifier")`; no fills → flag `mdd_without_antidepressant`; stroke: code startswith I63 or cited outpatient chart chunk matches `acute (stroke|cva|infarct)` → flag `acute_stroke_outpatient`; response status recomputed = conditions[0].status when conditions exist and status not in {refused, guideline_answer}; `guideline_answer` with any code → codes nulled, violation `codes_in_guideline_answer`.
- Produces: `score_confidence(retrieval, outcome, repair_attempts, self_confidence) -> Confidence` with weights dense 0.30, MEAT coverage of primary condition 0.30, verifier clean 0.25 (0 if any violation), no repair 0.10, self 0.05 (high 1 / medium 0.5 / low 0); critical → level forced `low`; bands ≥0.75 high, ≥0.5 medium. `human_review(outcome, confidence, status) -> HumanReview` (required if any code present, any flag, low confidence, or error_fallback; reasons listed; first reason when coded: "Coder sign-off required before any HCC submission").

- [ ] **Step 1:** Tests: `test_citation_extraction_formats`, `test_unknown_citation_removed_and_critical`, `test_quote_not_found`, `test_code_not_from_tool_nulled`, `test_guideline_only_evidence_downgrades`, `test_rule_out_forces_not_codeable`, `test_mdd_triggers_med_check_and_flag` (no model tool call → verifier record with `invoked_by == "verifier"`, flag present), `test_acute_stroke_text_flag`, `test_confidence_bands`, `test_critical_forces_low`, `test_human_review_required_when_coded`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** `pytest tests/test_verifier.py tests/test_confidence.py -q` → PASS.

### Task 9: Pipeline and telemetry

**Files:**
- Create: `app/pipeline.py`, `app/telemetry.py`; Test: `tests/test_pipeline.py`

**Interfaces:**
- Produces: `estimate_cost(model, usage, pricing) -> float` (reasoning tokens billed as output); `TraceLogger(logs_dir).write(record: dict)` (appends JSONL; query passed through `scrub`).
- Produces: `Pipeline(settings, store: IndexStore, embedder: Embedder, client: ChatClient, tools: ToolRegistry, logger: TraceLogger|None)`; `Pipeline.query(req: QueryRequest) -> QueryResponse`; `refusal_response(...)`, `fallback_response(...)` helpers (status `refused` / `error_fallback`, `llm_called` reflects reality).
- Flow: retrieve → if gate fails → refusal (`missing_information` from reason: unknown_patient → `"No documents for patient P-999"`, patient_required → `"patient_id"`, low_similarity/empty → `"No corpus content relevant to the question"`) → format_context → run_agent → error → fallback_response → verify → confidence → human_review → resolve citations to `Citation` (quote = first evidence quote for that id else first 160 chars of chunk) → `QueryResponse` (validated) → log.

- [ ] **Step 1:** Tests (FakeEmbedder + ScriptedChatClient + real ingested corpus from Task 2): `test_refusal_no_llm_call` (P-999 → status refused, `meta.llm_called` False, client not called), `test_supported_end_to_end` (scripted tool call + valid answer for P-102 → supported, I50.22, citations resolved to chunk ids, human_review required), `test_error_fallback_when_unparseable`, `test_trace_written` (one JSONL line, no `Jordan Mock` in it).
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** `pytest tests/test_pipeline.py -q` → PASS.

### Task 10: FastAPI + CLI

**Files:**
- Create: `app/main.py`, `cli.py`, `app/factory.py`, `app/render.py`; Test: `tests/test_api.py`

**Interfaces:**
- Produces: `build_pipeline(settings, embedder=None, client=None) -> Pipeline` (loads index; raises `FileNotFoundError` if absent); `run_ingest(settings, embedder=None) -> dict` (counts docs/chunks, PHI types found, latency).
- API: `GET /health` → `{"status":"ok","index_loaded":bool}`; `POST /ingest` → ingest summary; `POST /query` (`QueryRequest` → `QueryResponse`); no index → 503 `{"detail":"Index not built. POST /ingest or run `python cli.py ingest`."}`. Pipeline cached on app state; ingest refreshes it.
- CLI (typer): `ingest`, `ask QUERY [--patient] [--dos] [--prompt v1|v2] [--json] [--fault-tool-timeout] [--fault-malformed]`, `eval` (Task 12), `serve [--port 8000]`. `render.print_response(resp)` — rich panels: status badge, answer, conditions table (MEAT columns), flags, verifier, confidence, human review, meta line.

- [ ] **Step 1:** Tests (TestClient, dependency override with fakes): `test_health`, `test_query_without_index_503`, `test_query_validation_422` (empty query), `test_query_returns_schema` (response parses as `QueryResponse`).
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** `pytest tests/test_api.py -q` → PASS.
- [ ] **Step 5 (live):** `python cli.py ingest` → 9 docs, chunk count printed; `python cli.py ask "Is CHF supported for P-102?"` → supported panel; `python cli.py ask "What is the first-line treatment for lupus?"` → refused.

### Task 11: Prompt iteration v1 → v2 (live)

**Files:**
- Modify: `prompts/system_v1.md`, `prompts/system_v2.md`; Create: `prompts/CHANGELOG.md`

- [ ] **Step 1:** v1 = naive (answer from context, cite [Cn], JSON with the schema keys). Run the eval (Task 12) with `--prompt v1` on primary and on fallback model; record raw-metric failures.
- [ ] **Step 2:** v2 adds only what the observed failures justify, drawn from: tool-only codes, IV.H, MEAT definitions with examples, guideline-vs-patient evidence, primary condition first, refusal criteria, exact JSON skeleton, "no text outside JSON".
- [ ] **Step 3:** Re-run with v2; CHANGELOG lists observed failure → change → measured effect (from results files).

### Task 12: Evaluation harness

**Files:**
- Create: `eval/cases.yaml`, `eval/run_eval.py`, `eval/judge.py`; Test: `tests/test_eval.py`

**Interfaces:**
- Produces: case schema `{id, query, patient_id?, dos?, expected_status: str | list[str], expected_codes?: list[str] (any-of), expected_citation_docs?: list[str], expected_flags?: list[str]}`; 10 cases per spec §6.11.
- Produces: `score_case(case, resp: QueryResponse, raw_status: str|None, raw_codes: list[str]) -> dict` with booleans `status_ok`, `code_ok`, `citation_ok`, `flags_ok`, `verifier_clean`, and `raw_status_ok`, `raw_code_ok`; `pass = status_ok and code_ok and citation_ok and flags_ok`. Pipeline exposes raw (pre-verifier) answer via `Pipeline.last_raw: LLMAnswer|None`.
- `judge_faithfulness(client, judge_model, answer, cited_chunks) -> {"score": 1–5, "rationale": str}` (JSON parse via `extract_json_object`; failures → score None).
- `run_eval(prompt_version, model_override=None, judge=True) -> list[dict]`; writes `eval/results_{prompt}[_{model-tag}].json` and `.md` (table + totals: pass rate, raw vs final status accuracy, mean latency, total tokens, est. cost, mean judge score). CLI `eval` prints rich table.

- [ ] **Step 1:** Tests: `test_score_case_status_any_of`, `test_score_case_flags_required`, `test_cases_yaml_valid` (10 cases, statuses within enum).
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** `pytest tests/test_eval.py -q` → PASS.
- [ ] **Step 5 (live):** `python cli.py eval --prompt v2` → results files written; tune `gate_tau` only if a case fails on the gate, documenting the value.

### Task 13: Submission docs

**Files:**
- Create: `README.md`, `docs/architecture_note.md`, `docs/task2_answers.md`, `docs/demo_script.md`

- [ ] **Step 1:** README: setup (`pip install -r requirements.txt`, `.env`), commands, layout, sample output.
- [ ] **Step 2:** Architecture note (1–2 pages): diagram, prompt/reasoning design, grounding & guardrails, eval results (numbers from results files), limitations, HITL points, PHI handling, token cost/latency/scale (from measured meta), productionization.
- [ ] **Step 3:** Task 2 answers (6 sections, 1–2 pages), "Debug it" uses the parser (`<think>` + greedy regex + last-object) story with real code references; cost estimate uses the stated workflow (50k × 2k tokens) with explicit price assumptions.
- [ ] **Step 4:** Demo script: 5–10 min run sheet with exact commands (supported, rule-out, refusal, MDD flag, fault-injected repair + tool timeout, eval run).
- [ ] **Step 5:** Full verification: `pytest -q` all pass; `pytest -m live -q` pass; eval v2 run present.
