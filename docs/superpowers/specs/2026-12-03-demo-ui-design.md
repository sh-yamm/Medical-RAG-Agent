# Localhost demo UI: design

## Intent

A web page on the developer's own machine for showing interviewers the pipeline live. An interviewer types a
question (or picks a prepared case); the real pipeline runs; the page shows every stage and the final answer with
clickable `[Cn]` citations that reveal the exact source passage, plus metrics per question, for this session, and from
the evaluation runs.

**Goals**
- One command to start: `python cli.py serve`, then open `http://127.0.0.1:8000/`. Nothing new to install.
- Show the pipeline stage by stage: Gate 1, retrieval (6 chunks with meaning/keyword/merged scores), AI turns and
  tool calls, parse/repair, the AI's raw answer next to what the verifier changed, confidence and its five parts.
- The answer with clickable `[Cn]` markers; the cited passage is shown with its document, section, patient and date.
- Controls: prompt v1/v2, **thinking on/off**, and the two staged failures (broken AI reply, frozen code lookup).
- Metrics: per question (time per stage, tokens incl. thinking, cost, repairs), this session (from
  `logs/traces.jsonl`), evaluation (from `eval/runs/*.json` and `eval/results_v1.md`).
- Minimal, light theme, eye-pleasing colours. No dark theme.

**Non-goals**
- No live streaming of stages while the AI runs (all stages appear together when the answer returns; a running timer
  shows meanwhile).
- No login, no deployment beyond localhost, no new frontend toolchain.

**Anti-goals** (a failure even if it works)
- Changing the behaviour or response shape of the real `POST /query` API.
- Showing anything not produced by the real pipeline (no mocked answers in the UI).
- Faults or per-request overrides leaking into the production path.

## Constraints

- Python repo; FastAPI already serves the API. No Node, no build step, no CDN (the demo must work offline apart from the
  NVIDIA calls). Fonts: the IBM Plex `.woff2` files already in `scripts/fonts/`.
- Synthetic data only; the page keeps a visible "synthetic data" notice.
- The existing 122 tests stay green; new backend code is test-first.

## Approaches considered

1. **Plain HTML/CSS/JS in `web/`, served by the existing FastAPI app** — chosen. One command, no install, fully custom
   look, real API underneath.
2. React + Vite — better component model, but adds Node/npm and a build step to a Python repo.
3. Streamlit / Gradio — fastest to write, but a new dependency, generic look, a separate server, and awkward for the
   clickable citations and expandable stages.

## Design

**Files**
- `web/index.html`, `web/styles.css`, `web/app.js`, `web/fonts/` (copies of the Plex files) — the page.
- `app/demo_api.py` — a FastAPI router mounted by `app/main.py` under `/demo`, plus `GET /` serving `web/index.html`
  and `/web/*` as static files.
- Small, non-breaking additions in the core (below). `POST /query` is unchanged.

**Endpoints (demo only)**
- `POST /demo/query` — body: `query`, `prompt_version` (`v1`|`v2`), `reasoning` (bool), `fault_malformed` (bool),
  `fault_tool_timeout` (bool). Returns `{response: QueryResponse, trace: PipelineTrace}`.
  - Overrides are applied to a **per-request copy**: settings copied with `llm_reasoning` / `fault_malformed_json`
    set, and a new `ToolRegistry` with `fault_timeout` when asked. The shared pipeline is never mutated.
  - Same 503 handling as `/query` (no index, embedding service down).
  - Demo questions are logged to `logs/traces.jsonl` like any other, so they appear in the session metrics.
- `GET /demo/cases` — the prepared questions (from `eval/cases.yaml`: id, query) for the quick-pick buttons.
- `GET /demo/metrics` — `{session: {...}, eval: {...}}`:
  - session: from `logs/traces.jsonl` — questions, refusals, fallbacks, verifier-corrected answers, median and p90 AI
    time, median tokens in/out, total estimated cost; both all-time and since this server started.
  - eval: each `eval/runs/*.json` summary (v2, thinking on/off, two runs each) and the v1 summary table parsed from
    `eval/results_v1.md`.

**PipelineTrace** (new pydantic model)
- `gate`: patient, passed, reason, best similarity, threshold, allowed-chunk count.
- `chunks`: for each of the 6 — label, chunk_id, doc, doc_type, patient, date, section, full text, meaning similarity,
  keyword score, merged (RRF) score.
- `context_dropped`: labels dropped by the token budget.
- `raw_answer`: the AI's validated answer **before** the verifier (null if none).
- `confidence_components`: the five signals and their weights.
- `settings`: prompt version, thinking on/off, faults used.

**Core changes (non-breaking)**
- `Pipeline.query()` keeps its signature; its body moves into `Pipeline.run(req) -> (QueryResponse, PipelineTrace)`,
  and `query()` returns the response part. No shared mutable state is added.
- `ScoredChunk` gains a `bm25` score (internal dataclass).
- `confidence.py` exposes `confidence_components(...)`, used by `score_confidence` and by the trace (one formula).

**Page layout** (one page, two tabs)
- **Ask**: question box; quick-pick buttons; toggles for prompt, thinking, and the two faults; Ask button with a running
  timer. Result: a horizontal stage strip (Gate → Retrieve → AI & tools → Parse → Verifier → Confidence), each stage
  expandable; then the answer card (status badge, answer text with `[Cn]` buttons, conditions with MEAT, code, flags,
  confidence, human review, missing information) beside a source panel that shows the selected chunk and highlights the
  quoted words; then per-question metrics.
- **Metrics**: session cards, then evaluation table and charts (v1 vs v2 pass rate; thinking on vs off for time,
  tokens, cost).

**Look**: light background (warm off-white), white cards, soft borders, one calm accent (teal-blue), status colours
muted (green supported, amber insufficient/uncertain, slate guideline, rose refused/fallback). IBM Plex Sans / Mono.
Generous spacing, no heavy shadows, no dark theme.

**Errors**: 422 and 503 shown as readable messages in the page; network errors likewise; the Ask button is disabled
while a request runs.

**Tests (new)**: demo endpoints via FastAPI `TestClient` with `FakeEmbedder` / `ScriptedChatClient` — trace shape and
contents; thinking override reaches the chat client; faults apply per request and do not leak into the next request;
`POST /query` output unchanged; metrics from fixture log and run files; `GET /` serves the page.

## Left to the builder

Exact CSS values, chart rendering (inline SVG drawn by `app.js`), copy text, quick-pick labels.
