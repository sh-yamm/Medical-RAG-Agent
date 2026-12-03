// Medical-RAG-Agent demo UI. Plain JS; talks to /demo/* on the same FastAPI server.
"use strict";

/* ---------------- small DOM helper (never sets innerHTML from data) ---------------- */
function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "dataset") Object.assign(el.dataset, v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.append(kid instanceof Node ? kid : String(kid));
  }
  return el;
}
const $ = (sel) => document.querySelector(sel);

/* ---------------- wording ---------------- */
const STATUS = {
  supported: ["Supported", "ok"],
  insufficient_evidence: ["Insufficient evidence", "warn"],
  not_codeable_uncertain: ["Not codeable: the doctor was not sure", "warn"],
  guideline_answer: ["Rules answer", "info"],
  refused: ["Refused", "stop"],
  error_fallback: ["No validated answer", "stop"],
};
const GATE = {
  unknown_patient: "No notes exist for this patient, so nothing was searched.",
  no_note_for_dos: "This patient has no note on that visit date.",
  patient_required: "This reads as a question about someone's chart, but no patient was named.",
  low_similarity: "Nothing in the documents is close enough to the question.",
  empty_retrieval: "No documents were eligible for this question.",
};
const FLAGS = {
  acute_stroke_outpatient: "Acute stroke at a clinic follow-up (audit red flag)",
  mdd_without_antidepressant: "Depression with no antidepressant picked up (audit red flag)",
};
const VIOLATION = {
  unknown_citation: "cited a chunk that was not retrieved; marker removed",
  quote_not_found: "quote not found in the cited chunk; quote removed",
  code_not_from_tool: "code not returned by the lookup tool; code removed",
  code_in_text_not_from_tool: "code in the answer text not returned by the tool; flagged",
  no_patient_meat_evidence: "no proof from this patient's own note; downgraded to insufficient evidence",
  uncertain_diagnosis: "doctor's wording is uncertain (r/o, probable…); set to not codeable, code removed",
  codes_in_guideline_answer: "codes in a rules answer; removed",
  supported_without_conditions: "marked supported without any condition; downgraded",
};
const COMPONENT = {
  retrieval_match: "Retrieval match",
  meat_coverage: "MEAT coverage",
  verifier_clean: "Verifier found nothing",
  no_repair: "No format repair",
  self_rating: "AI's own rating",
};
const CASE_LABELS = {
  e01: "Diabetes with kidney damage, P-101", e02: "Heart failure, P-102", e03: "History only, P-103",
  e04: "r/o COPD, P-104", e05: "Old stroke written as acute, P-105", e06: "Depression, no fill, P-106",
  e07: "What does MEAT mean?", e08: "Off-topic: lupus", e09: "Unknown patient P-999", e10: "Trick question",
};
const MEAT = [["monitor", "Monitor"], ["evaluate", "Evaluate"], ["assess", "Assess"], ["treat", "Treat"]];

const fmtMs = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`);
const fmtInt = (n) => Number(n || 0).toLocaleString("en-US");
const fmtUsd = (n) => (n ? `$${n < 0.01 ? n.toFixed(4) : n.toFixed(3)}` : "$0");
const pct = (x) => `${Math.round((x || 0) * 100)} %`;
const shortModel = (m) => (m ? m.split("/").pop() : "none");
const violationText = (v) => {
  const [kind, ...rest] = v.split(":");
  const what = rest.join(":");
  return `${VIOLATION[kind] || kind}${what ? ` (${what})` : ""}`;
};

/* ---------------- state ---------------- */
const state = { data: null, openStage: null, selected: null };

/* ---------------- API ---------------- */
async function api(path, options) {
  let res;
  try {
    res = await fetch(path, options);
  } catch {
    throw new Error("The server is not reachable. Start it with: python cli.py serve");
  }
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (Array.isArray(body.detail)) detail = body.detail.map((d) => `${d.loc.slice(-1)[0]}: ${d.msg}`).join("; ");
      else if (body.detail) detail = body.detail;
    } catch { /* keep status text */ }
    throw new Error(detail);
  }
  return res.json();
}

/* ---------------- tabs ---------------- */
function setupTabs() {
  const tabs = [...document.querySelectorAll('[role="tab"]')];
  const select = (tab, focus) => {
    for (const t of tabs) {
      const on = t === tab;
      t.setAttribute("aria-selected", on);
      t.tabIndex = on ? 0 : -1;
      document.getElementById(t.id.replace("tab-", "panel-")).hidden = !on;
    }
    if (focus) tab.focus();
    if (tab.id === "tab-metrics") loadMetrics();
  };
  for (const t of tabs) {
    t.addEventListener("click", () => select(t, false));
    t.addEventListener("keydown", (e) => {
      const i = tabs.indexOf(t);
      const next = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
      if (next === undefined) return;
      e.preventDefault();
      select(tabs[(next + tabs.length) % tabs.length], true);
    });
  }
}

/* ---------------- ask ---------------- */
let timerId = null;
function setBusy(busy) {
  $("#ask-btn").disabled = busy;
  $("#ask-btn").textContent = busy ? "Running" : "Ask";
  for (const b of document.querySelectorAll(".pick")) b.disabled = busy;
  const t0 = performance.now();
  clearInterval(timerId);
  if (busy) {
    $("#status").textContent = "Running the pipeline…";
    timerId = setInterval(() => { $("#timer").textContent = `${((performance.now() - t0) / 1000).toFixed(1)} s`; }, 100);
  } else {
    $("#timer").textContent = "";
  }
}

async function ask() {
  const form = $("#ask-form");
  const query = $("#q").value.trim();
  $("#error").hidden = true;
  if (!query) { showError("Type a question first."); $("#q").focus(); return; }
  const body = {
    query,
    prompt_version: form.prompt.value,
    reasoning: form.thinking.value === "on",
    fault_malformed: form.fault_malformed.checked,
    fault_tool_timeout: form.fault_tool_timeout.checked,
  };
  setBusy(true);
  try {
    const data = await api("/demo/query", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    state.data = data;
    state.openStage = defaultStage(data);
    state.selected = firstCited(data);
    render();
    $("#status").textContent = `Answer ready: the pipeline took ${data.response.meta.latency_ms.total ? fmtMs(data.response.meta.latency_ms.total) : "under 1 ms"}.`;
    if (!$("#panel-metrics").hidden) loadMetrics();
  } catch (err) {
    $("#status").textContent = "";
    showError(err.message);
  } finally {
    setBusy(false);
  }
}

function showError(msg) {
  const el = $("#error");
  el.replaceChildren(h("strong", {}, "Could not run the question. "), msg);
  el.hidden = false;
}

function defaultStage({ response, trace }) {
  if (!trace.gate.passed) return "gate";
  if (response.status === "error_fallback") return "parse";
  if (response.verifier.violations.length || response.risk_flags.length) return "verify";
  return "retrieve";
}

function firstCited({ response, trace }) {
  // open on the first cited chunk that has a word-for-word quote, so the highlight is visible straight away
  const labels = new Set(trace.chunks.map((c) => c.label));
  const quoted = new Set(response.conditions.flatMap((c) => c.evidence_quotes.map((q) => q.citation)));
  const inText = [...response.answer.matchAll(/C\d+/g)].map((m) => m[0]).filter((l) => labels.has(l));
  return inText.find((l) => quoted.has(l)) || [...quoted].find((l) => labels.has(l)) || inText[0]
    || response.citations[0]?.id || trace.chunks[0]?.label || null;
}

/* ---------------- render ---------------- */
function render() {
  $("#empty").hidden = true;
  $("#result").hidden = false;
  renderStages();
  renderAnswer();
  renderSheet();
  renderQuestionMetrics();
}

function stageList({ response: r, trace: t }) {
  const passed = t.gate.passed;
  const llm = r.meta.llm_called;
  const tools = r.tool_calls;
  const failedTools = tools.filter((x) => x.status !== "ok").length;
  const modelTools = tools.filter((x) => x.invoked_by === "model").length;
  const v = r.verifier.violations.length;
  return [
    { id: "gate", name: "Gate 1",
      state: passed ? "ok" : "stop",
      sum: passed ? (t.gate.patient_id ? `Patient ${t.gate.patient_id} found` : "Rules question, no patient needed")
                  : "Refused before the AI" },
    { id: "retrieve", name: "Retrieve",
      state: passed ? "ok" : "skip",
      sum: passed ? `${t.chunks.length} chunks, best match ${t.gate.best_similarity.toFixed(2)}` : "Not run" },
    { id: "ai", name: "AI and tools",
      state: !llm ? "skip" : failedTools ? "warn" : "ok",
      sum: !llm ? "Not called" : `${fmtMs(r.meta.latency_ms.agent || 0)}, ${modelTools} tool call${modelTools === 1 ? "" : "s"}${failedTools ? `, ${failedTools} failed` : ""}` },
    { id: "parse", name: "Format check",
      state: !llm ? "skip" : r.status === "error_fallback" ? "stop" : r.meta.repair_attempts ? "warn" : "ok",
      sum: !llm ? "Not run" : r.status === "error_fallback" ? "Could not be fixed"
        : r.meta.repair_attempts ? `Valid after ${r.meta.repair_attempts} repair${r.meta.repair_attempts > 1 ? "s" : ""}` : "Valid first time" },
    { id: "verify", name: "Verifier",
      state: !t.raw_answer ? "skip" : v || r.risk_flags.length ? "warn" : "ok",
      sum: !t.raw_answer ? "Not run" : `${v ? `${v} fix${v > 1 ? "es" : ""}` : "No fixes"}${r.risk_flags.length ? `, ${r.risk_flags.length} red flag${r.risk_flags.length > 1 ? "s" : ""}` : ""}` },
    { id: "confidence", name: "Confidence",
      state: r.confidence.level === "high" ? "ok" : r.confidence.level === "medium" ? "warn" : passed ? "stop" : "skip",
      sum: `${r.confidence.score.toFixed(2)} ${r.confidence.level}, review ${r.human_review.required ? "required" : "not needed"}` },
  ];
}

function renderStages() {
  const list = $("#stages");
  list.replaceChildren(...stageList(state.data).map((s) => h("li", {},
    h("button", {
      type: "button", class: "stage", "aria-expanded": String(state.openStage === s.id),
      dataset: { state: s.state },
      onclick: () => { state.openStage = state.openStage === s.id ? null : s.id; renderStages(); },
    }, h("span", { class: "stage-head" }, s.name), h("span", { class: "stage-sum" }, s.sum)))));
  const detail = $("#stage-detail");
  detail.replaceChildren(...(state.openStage ? STAGE_DETAIL[state.openStage](state.data) : []).filter(Boolean));
}

const STAGE_DETAIL = {
  gate({ trace: t }) {
    const g = t.gate;
    return [
      h("h3", {}, g.passed ? "Passed: the AI may be asked" : "Refused before any AI call"),
      h("p", { class: "lead" }, g.passed
        ? "Checks that run before the AI: is the patient known, is the question on topic, and is a patient named when the question is about a chart. A refusal here costs nothing."
        : GATE[g.reason] || g.reason),
      h("dl", { class: "kv" },
        h("dt", {}, "Patient read from the question"), h("dd", {}, g.patient_id || "none (rules question)"),
        h("dt", {}, "Chunks allowed after the patient filter"), h("dd", {}, g.allowed_chunks ? `${g.allowed_chunks} of 44 (this patient's note + the rulebooks)` : "none"),
        h("dt", {}, "Best meaning match"), h("dd", {}, `${g.best_similarity.toFixed(3)} (refuses below ${g.threshold.toFixed(2)})`),
        h("dt", {}, "Decision"), h("dd", {}, g.passed ? "pass" : `refuse: ${g.reason}`)),
    ];
  },

  retrieve({ response: r, trace: t }) {
    if (!t.chunks.length) return [h("h3", {}, "No retrieval"), h("p", { class: "lead" }, "Gate 1 stopped the question first.")];
    const cited = new Set(r.citations.map((c) => c.id));
    const maxDense = Math.max(...t.chunks.map((c) => c.dense), 0.01);
    const maxBm = Math.max(...t.chunks.map((c) => c.bm25), 0.01);
    return [
      h("h3", {}, "The 6 chunks handed to the AI"),
      h("p", { class: "lead" }, "Meaning search (FAISS, numbers from the embedding model) and keyword search (BM25) each rank this patient's chunks and the rulebooks; Reciprocal Rank Fusion merges the two lists. Select a row to read the chunk."),
      h("div", { class: "table-wrap" }, h("table", {},
        h("thead", {}, h("tr", {}, h("th", {}, "Label"), h("th", {}, "Document"), h("th", {}, "Section"),
          h("th", {}, "Meaning"), h("th", {}, "Keyword"), h("th", { class: "num" }, "Merged"), h("th", {}, "Cited"))),
        h("tbody", {}, t.chunks.map((c) => h("tr", {
          class: `clickable${state.selected === c.label ? " is-selected" : ""}`, tabindex: "0",
          onclick: () => selectChunk(c.label),
          onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); selectChunk(c.label); } },
        },
          h("td", {}, h("span", { class: "cite" }, c.label)),
          h("td", {}, c.doc_type === "guideline" ? `${c.doc_id} (rulebook)` : c.doc_id),
          h("td", {}, c.section),
          h("td", {}, h("span", { class: "bar", style: `width:${Math.round(60 * c.dense / maxDense)}px` }), c.dense.toFixed(3)),
          h("td", {}, h("span", { class: "bar", style: `width:${Math.round(60 * c.bm25 / maxBm)}px;opacity:.45` }), c.bm25.toFixed(2)),
          h("td", { class: "num" }, c.rrf.toFixed(4)),
          h("td", {}, cited.has(c.label) ? "yes" : "")))))),
      t.context_dropped.length ? h("p", { class: "lead" }, `Dropped by the 3,000-token budget: ${t.context_dropped.join(", ")}`) : null,
    ];
  },

  ai({ response: r, trace: t }) {
    if (!r.meta.llm_called) return [h("h3", {}, "The AI was not called"), h("p", { class: "lead" }, "Gate 1 refused the question, so no tokens were spent.")];
    const m = r.meta;
    return [
      h("h3", {}, "The AI and its tools"),
      h("p", { class: "lead" }, "The AI reads the system rules, the labelled chunks and the question. It cannot run tools itself: it asks, Python runs the tool (3 s limit, 1 retry) and sends the result back. Tool errors come back as data, never as a crash."),
      h("dl", { class: "kv" },
        h("dt", {}, "Model"), h("dd", {}, shortModel(m.model), m.fallback_used ? " (backup model used)" : ""),
        h("dt", {}, "Prompt"), h("dd", {}, t.settings.prompt_version),
        h("dt", {}, "Thinking"), h("dd", {}, t.settings.reasoning ? "on" : "off", m.escalated ? " (re-run once with thinking on)" : ""),
        h("dt", {}, "Tokens"), h("dd", {}, `${fmtInt(m.tokens_in)} in, ${fmtInt(m.tokens_out)} out, of which ${fmtInt(m.reasoning_tokens)} hidden thinking`),
        h("dt", {}, "AI time"), h("dd", {}, fmtMs(m.latency_ms.agent || 0))),
      h("div", { class: "block" }, h("p", { class: "block-title" }, `Tool calls (${r.tool_calls.length})`),
        r.tool_calls.length ? r.tool_calls.map(toolView) : h("p", { class: "muted" }, "No tools were called.")),
    ];
  },

  parse({ response: r, trace: t }) {
    if (!r.meta.llm_called) return [h("h3", {}, "Not run"), h("p", { class: "lead" }, "There was no AI reply to check.")];
    const m = r.meta;
    return [
      h("h3", {}, r.status === "error_fallback" ? "The reply could not be fixed" : "The reply matches the required format"),
      h("p", { class: "lead" }, "The raw text is cleaned (hidden thinking and formatting marks removed), the last complete JSON object is taken, and it is checked field by field against the schema. If it fails, the AI is told exactly what is wrong, at most twice, with tools and thinking off."),
      h("dl", { class: "kv" },
        h("dt", {}, "Repairs"), h("dd", {}, String(m.repair_attempts)),
        h("dt", {}, "Re-run with thinking on"), h("dd", {}, m.escalated ? "yes" : "no"),
        h("dt", {}, "Simulated broken reply"), h("dd", {}, t.settings.fault_malformed ? "on (the reply was cut in half)" : "off")),
      m.parse_errors.length ? h("div", { class: "block" }, h("p", { class: "block-title" }, "Format errors sent back to the AI"),
        h("ul", { class: "list" }, m.parse_errors.map((e) => h("li", {}, h("code", {}, e))))) : null,
    ];
  },

  verify({ response: r, trace: t }) {
    if (!t.raw_answer) return [h("h3", {}, "Not run"), h("p", { class: "lead" }, "There was no valid AI answer to check.")];
    const raw = t.raw_answer;
    const rows = [["Status", raw.status, r.status]];
    raw.conditions.forEach((c, i) => {
      const f = r.conditions[i] || {};
      rows.push([`${c.condition}: status`, c.status, f.status ?? "removed"]);
      rows.push([`${c.condition}: code`, c.icd10_code || "none", f.icd10_code || "none"]);
    });
    return [
      h("h3", {}, r.verifier.violations.length ? "The verifier corrected the AI" : "The verifier found nothing to correct"),
      h("p", { class: "lead" }, "Eight plain-Python rules check everything checkable: citations exist, quotes are really in the chunk, codes came from the lookup tool, proof comes from this patient's own note, uncertain wording blocks coding, two audit red flags, and only a supported illness keeps a code."),
      h("div", { class: "table-wrap" }, h("table", {},
        h("thead", {}, h("tr", {}, h("th", {}, ""), h("th", {}, "The AI said"), h("th", {}, "After the verifier"))),
        h("tbody", {}, rows.map(([k, a, b]) => h("tr", {}, h("td", {}, k),
          h("td", {}, h("span", { class: a !== b ? "diff was" : "" }, a)), h("td", {}, h("strong", {}, b))))))),
      h("div", { class: "block" }, h("p", { class: "block-title" }, "Rules that fired"),
        r.verifier.violations.length
          ? h("ul", { class: "list" }, r.verifier.violations.map((v) => h("li", {}, violationText(v))))
          : h("p", { class: "muted" }, "None.")),
      r.risk_flags.length ? h("div", { class: "block" }, h("p", { class: "block-title" }, "Red flags raised"),
        h("div", { class: "flags" }, r.risk_flags.map((f) => h("span", { class: "flag" }, FLAGS[f] || f)))) : null,
    ];
  },

  confidence({ response: r, trace: t }) {
    const comp = Object.entries(t.confidence_components || {});
    return [
      h("h3", {}, `Confidence ${r.confidence.score.toFixed(2)}, ${r.confidence.level}`),
      h("p", { class: "lead" }, "Computed from signals the system can observe, not taken from the AI: high from 0.75, medium from 0.50. A critical problem (an invented citation or code) forces low."),
      comp.length ? h("div", { class: "table-wrap" }, h("table", {},
        h("thead", {}, h("tr", {}, h("th", {}, "Signal"), h("th", { class: "num" }, "Value"), h("th", { class: "num" }, "Weight"), h("th", {}, "Points"))),
        h("tbody", {}, comp.map(([k, v]) => h("tr", {}, h("td", {}, COMPONENT[k] || k),
          h("td", { class: "num" }, v.value.toFixed(2)), h("td", { class: "num" }, `${Math.round(v.weight * 100)} %`),
          h("td", {}, h("span", { class: "bar", style: `width:${Math.round(160 * v.value * v.weight)}px` }), (v.value * v.weight).toFixed(3))))))) : null,
      h("div", { class: "block" }, h("p", { class: "block-title" }, "Why"),
        h("ul", { class: "list" }, r.confidence.reasons.map((x) => h("li", {}, x)))),
      h("div", { class: "block" }, h("p", { class: "block-title" }, "Human review"),
        r.human_review.required
          ? h("ul", { class: "list" }, r.human_review.reasons.map((x) => h("li", {}, x)))
          : h("p", { class: "muted" }, "Not required: nothing to code and nothing flagged.")),
    ];
  },
};

function toolView(t) {
  const args = Object.entries(t.args || {}).map(([k, v]) => `${k}="${v}"`).join(", ");
  let result;
  if (t.status !== "ok") result = t.result?.error || t.status;
  else if (t.name === "lookup_icd10_hcc") {
    const m = t.result.matches || [];
    result = m.length ? m.map((x) => `${x.icd10} ${x.description}${x.hcc_v28 ? ` (${x.hcc_v28})` : ""}`).join("; ") : "no match";
  } else if (t.name === "check_medication_history") {
    const f = t.result.fills || [];
    result = f.length ? f.map((x) => `${x.drug} on ${x.fill_date}`).join("; ") : `no ${t.args.drug_class} fills found`;
  } else result = JSON.stringify(t.result);
  return h("div", { class: "tool" },
    h("span", { class: "tool-call" }, `${t.name}(${args})`),
    h("span", {}, result),
    h("span", { class: "tool-meta" },
      `${t.status === "ok" ? "ok" : t.status.toUpperCase()}, ${t.latency_ms} ms, called by ${t.invoked_by === "verifier" ? "the verifier itself" : "the AI"}`));
}

/* answer text with clickable [Cn] markers */
function withCitations(text) {
  const out = [];
  let last = 0;
  for (const m of text.matchAll(/\[([^\[\]]+)\]/g)) {
    const ids = m[1].match(/\bC\d+\b/g);
    if (!ids) continue;
    out.push(text.slice(last, m.index));
    for (const id of ids) out.push(citeButton(id));
    last = m.index + m[0].length;
  }
  out.push(text.slice(last));
  return out;
}

function citeButton(id) {
  return h("button", {
    type: "button", class: "cite", "aria-pressed": String(state.selected === id),
    "aria-label": `Show source ${id}`, onclick: () => selectChunk(id),
  }, id);
}

function selectChunk(id) {
  state.selected = id;
  for (const b of document.querySelectorAll("button.cite")) b.setAttribute("aria-pressed", String(b.textContent === id));
  for (const tr of document.querySelectorAll("#stage-detail tr.clickable")) {
    tr.classList.toggle("is-selected", tr.querySelector(".cite")?.textContent === id);
  }
  renderSheet();
  if (window.matchMedia("(max-width: 1020px)").matches) $("#sheet").scrollIntoView({ block: "nearest" });
}

function renderAnswer() {
  const { response: r } = state.data;
  const [label, tone] = STATUS[r.status] || [r.status, "info"];
  const parts = [
    h("div", { class: "answer-top" },
      h("span", { class: `badge ${tone}` }, label),
      h("span", { class: "conf" }, `Confidence ${r.confidence.level} (${r.confidence.score.toFixed(2)})`)),
    h("p", { class: "answer-text" }, withCitations(r.answer)),
  ];

  for (const c of r.conditions) {
    const [cl, ctone] = STATUS[c.status] || [c.status, "info"];
    parts.push(h("section", { class: "block" },
      h("div", { class: "cond-line" },
        h("span", { class: "cond-name" }, c.condition),
        h("span", { class: `badge ${ctone}` }, cl),
        c.icd10_code ? h("span", {}, h("span", { class: "code" }, c.icd10_code), c.hcc_v28 ? ` ${c.hcc_v28}` : "") : h("span", { class: "muted" }, "no code")),
      h("div", { class: "meat", role: "list", "aria-label": "MEAT evidence" }, MEAT.map(([k, name]) => {
        const ids = c.meat[k] || [];
        return h("div", { class: ids.length ? "has" : "", role: "listitem" },
          h("span", { class: "meat-k" }, h("b", {}, name[0]), name.slice(1)),
          ids.length ? ids.map(citeButton) : h("span", { class: "muted" }, "none"));
      })),
      c.evidence_quotes.length ? h("ul", { class: "quotes" }, c.evidence_quotes.map((q) =>
        h("li", {}, citeButton(q.citation), " ", `“${q.quote}”`))) : null));
  }

  if (r.risk_flags.length) {
    parts.push(h("section", { class: "block" }, h("p", { class: "block-title" }, "Red flags"),
      h("div", { class: "flags" }, r.risk_flags.map((f) => h("span", { class: "flag" }, FLAGS[f] || f)))));
  }
  parts.push(h("section", { class: "block" }, h("p", { class: "block-title" }, "Human review"),
    r.human_review.required
      ? [h("p", { class: "review-yes" }, "Required"), h("ul", { class: "list" }, r.human_review.reasons.map((x) => h("li", {}, x)))]
      : h("p", { class: "review-no" }, "Not required")));
  if (r.missing_information.length) {
    parts.push(h("section", { class: "block" }, h("p", { class: "block-title" }, "Missing information"),
      h("ul", { class: "list" }, r.missing_information.map((x) => h("li", {}, x)))));
  }
  $("#answer").replaceChildren(...parts);
}

/* the source panel: the chunk as a page of the chart, quoted words marked */
function quotesFor(label) {
  const { response: r } = state.data;
  return r.conditions.flatMap((c) => c.evidence_quotes).filter((q) => q.citation === label).map((q) => q.quote);
}

function findSpan(text, quote) {
  const lower = text.toLowerCase();
  let i = lower.indexOf(quote.toLowerCase());
  if (i >= 0) return [i, i + quote.length];
  // tolerate whitespace and trailing punctuation differences
  const q = quote.trim().replace(/[.;,]+$/, "");
  i = lower.indexOf(q.toLowerCase());
  return i >= 0 ? [i, i + q.length] : null;
}

function markedText(text, quotes) {
  const spans = quotes.map((q) => findSpan(text, q)).filter(Boolean).sort((a, b) => a[0] - b[0]);
  const merged = [];
  for (const s of spans) {
    const prev = merged[merged.length - 1];
    if (prev && s[0] <= prev[1]) prev[1] = Math.max(prev[1], s[1]); else merged.push([...s]);
  }
  const out = [];
  let last = 0;
  for (const [a, b] of merged) {
    out.push(text.slice(last, a), h("mark", {}, text.slice(a, b)));
    last = b;
  }
  out.push(text.slice(last));
  return { nodes: out, found: merged.length, missing: quotes.filter((q) => !findSpan(text, q)) };
}

function renderSheet() {
  const sheet = $("#sheet");
  const { trace: t, response: r } = state.data;
  const chunk = t.chunks.find((c) => c.label === state.selected);
  if (!chunk) {
    sheet.replaceChildren(h("p", { class: "sheet-empty" }, r.status === "refused"
      ? "Nothing was retrieved: the question was refused before any search or AI call."
      : "Select a [C] marker or a retrieved chunk to read its source passage."));
    return;
  }
  const quotes = quotesFor(chunk.label);
  const { nodes, found, missing } = markedText(chunk.text, quotes);
  const isNote = chunk.doc_type === "chart_note";
  sheet.replaceChildren(
    h("div", { class: "sheet-head" },
      h("div", { class: "sheet-label" }, h("span", { class: "cite" }, chunk.label),
        h("span", { class: "sheet-doc" }, isNote ? `Visit note ${chunk.doc_id}` : `Rulebook ${chunk.doc_id}`)),
      h("div", { class: "sheet-meta" },
        isNote ? h("span", {}, `Patient ${chunk.patient_id}`) : h("span", {}, "Rules, never patient evidence"),
        isNote ? h("span", {}, `Visit ${chunk.dos}`) : null,
        isNote && chunk.encounter_type ? h("span", {}, chunk.encounter_type === "outpatient" ? "Clinic visit (outpatient)" : chunk.encounter_type) : null,
        h("span", { class: "mono" }, chunk.chunk_id))),
    h("div", { class: "sheet-body" }, h("span", { class: "sheet-section" }, chunk.section), ...nodes),
    h("div", { class: "sheet-foot" },
      h("span", {}, quotes.length
        ? `${found} quoted passage${found === 1 ? "" : "s"} marked. The verifier checked each quote is really in this chunk.`
        : "Cited as evidence without a word-for-word quote."),
      ...missing.map((q) => h("span", { class: "sheet-quote" }, `Quoted (matched loosely): “${q}”`)),
      h("span", {}, `Meaning ${chunk.dense.toFixed(3)}, keyword ${chunk.bm25.toFixed(2)}, merged ${chunk.rrf.toFixed(4)}`)));
}

function renderQuestionMetrics() {
  const { response: r } = state.data;
  const m = r.meta;
  const lt = m.latency_ms;
  const total = lt.total || 0;
  const parts = [["retrieve", lt.retrieve || 0, "Retrieval"], ["agent", lt.agent || 0, "AI and tools"], ["verify", lt.verify || 0, "Verifier"]];
  const other = Math.max(0, total - parts.reduce((s, p) => s + p[1], 0));
  const thinkingShare = m.tokens_out ? m.reasoning_tokens / m.tokens_out : 0;
  $("#qmetrics").replaceChildren(...[
    h("div", { class: "stats" },
      stat(fmtMs(total), "Total time"),
      stat(fmtMs(lt.agent || 0), "AI and tools"),
      stat(`${fmtMs(lt.retrieve || 0)} / ${fmtMs(lt.verify || 0)}`, "Retrieval / verifier"),
      stat(fmtInt(m.tokens_in), "Tokens in"),
      stat(fmtInt(m.tokens_out), `Tokens out (${pct(thinkingShare)} thinking)`),
      stat(fmtUsd(m.est_cost_usd), "Estimated cost"),
      stat(String(m.repair_attempts), "Format repairs"),
      stat(shortModel(m.model), "Model", true)),
    total ? h("div", { class: "timebar", role: "img", "aria-label": `Time split: ${parts.map((p) => `${p[2]} ${fmtMs(p[1])}`).join(", ")}` },
      parts.concat([["other", other, "Other"]]).filter((p) => p[1] > 0).map(([k, v]) =>
        h("span", { class: `c-${k}`, style: `width:${(100 * v) / total}%` }))) : null,
    h("div", { class: "legend" },
      parts.map(([k, v, name]) => h("span", {}, h("i", { class: `c-${k}` }), `${name} ${fmtMs(v)}`)),
      h("span", {}, h("i", { class: "c-other" }), `Other ${fmtMs(other)}`)),
    h("p", { class: "muted", style: "margin-top:10px;font-size:13px" },
      "Cost uses assumed prices ($0.30 in / $0.90 out per million tokens); the NVIDIA trial service used here is free."),
  ].filter(Boolean));
}

function stat(v, k, small) {
  return h("div", {}, h("div", { class: small ? "stat-v stat-small" : "stat-v" }, v), h("div", { class: "stat-k" }, k));
}

/* ---------------- metrics tab ---------------- */
let metricsScope = "since_start";
async function loadMetrics() {
  const box = $("#metrics");
  try {
    const m = await api("/demo/metrics");
    box.replaceChildren(sessionPanel(m.session), evalPanel(m.eval));
  } catch (err) {
    box.replaceChildren(h("div", { class: "error" }, `Could not load metrics. ${err.message}`));
  }
}

function sessionPanel(session) {
  const s = session[metricsScope];
  const counts = Object.entries(s.status_counts || {});
  const total = counts.reduce((a, [, n]) => a + n, 0);
  const scope = h("fieldset", { class: "seg" }, h("legend", {}, "Show"),
    [["since_start", "Since the server started"], ["all", "Everything logged"]].map(([v, name]) =>
      h("label", {}, h("input", { type: "radio", name: "scope", value: v, checked: metricsScope === v,
        onchange: () => { metricsScope = v; $("#metrics").firstChild.replaceWith(sessionPanel(session)); } }), h("span", {}, name))));
  return h("section", { class: "panel" },
    h("div", { class: "panel-head" }, h("h2", {}, "Questions asked"), scope),
    h("p", { class: "panel-note" }, "Read from logs/traces.jsonl: one line per question, with timings, tokens, cost and what the verifier changed. Note text and answers are never logged."),
    s.questions ? [
      h("div", { class: "stats" },
        stat(fmtInt(s.questions), "Questions"),
        stat(fmtInt(s.llm_answers), "Answered by the AI"),
        stat(fmtInt(s.refused), "Refused at Gate 1"),
        stat(fmtInt(s.verifier_corrected), "Corrected by the verifier"),
        stat(fmtInt(s.fallbacks), "No validated answer"),
        stat(fmtMs(s.ai_ms_median), "Median AI time"),
        stat(fmtMs(s.ai_ms_p90), "AI time, slowest 1 in 10"),
        stat(pct(s.thinking_share), "Output that was thinking"),
        stat(fmtUsd(s.total_cost_usd), "Estimated cost, total")),
      h("div", { class: "status-strip", role: "img", "aria-label": counts.map(([k, n]) => `${(STATUS[k] || [k])[0]} ${n}`).join(", ") },
        counts.map(([k, n]) => h("span", { class: `s-${k in STATUS ? k : "unknown"}`, style: `width:${(100 * n) / total}%` }))),
      h("div", { class: "legend" }, counts.map(([k, n]) =>
        h("span", {}, h("i", { class: `s-${k in STATUS ? k : "unknown"}` }), `${(STATUS[k] || [k])[0]} ${n}`))),
    ] : h("p", { class: "muted" }, "No questions yet. Ask one on the Ask tab."));
}

function mean(xs) { return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0; }

function evalPanel(ev) {
  const runs = ev.runs || [];
  const on = runs.filter((r) => r.prompt === "v2" && r.reasoning === "on").map((r) => r.summary);
  const off = runs.filter((r) => r.prompt === "v2" && r.reasoning === "off").map((r) => r.summary);
  const v1 = ev.v1 || {};
  const v2pass = mean(runs.filter((r) => r.prompt === "v2").map((r) => r.summary.pass_rate));
  const avg = (rs, k) => mean(rs.map((s) => s[k] || 0));

  const hbar = (label, value, max, text, alt) => h("div", { class: "hbar-row" },
    h("span", {}, label),
    h("span", { class: "hbar-track" }, h("span", { class: `hbar-fill${alt ? " alt" : ""}`, style: `display:block;width:${max ? (100 * value) / max : 0}%` })),
    h("span", { class: "hbar-val" }, text));
  const pair = (title, a, b, fmt) => h("div", {}, h("h3", {}, title),
    hbar("Thinking on", a, Math.max(a, b), fmt(a)), hbar("Thinking off", b, Math.max(a, b), fmt(b), true));

  const table = [["v1", null, v1], ...runs.map((r) => [r.prompt, r, r.summary])];
  return h("section", { class: "panel" },
    h("div", { class: "panel-head" }, h("h2", {}, "Evaluation: 10 test questions with known answers")),
    h("p", { class: "panel-note" }, "Each run sends all 10 cases through the real system. A case passes only if the verdict, code, citations, red flags and review decision are all right. Raw = the AI's own answer before the verifier; final = after it."),
    h("div", { class: "compare" },
      h("div", {}, h("h3", {}, "Prompt v1 vs v2, cases passed"),
        hbar("v1", v1.pass_rate || 0, 1, pct(v1.pass_rate)),
        hbar("v2 (4 runs)", v2pass, 1, pct(v2pass))),
      on.length && off.length ? pair("Mean AI time per answer", avg(on, "llm_latency_ms_mean_of_llm_cases"), avg(off, "llm_latency_ms_mean_of_llm_cases"), fmtMs) : null,
      on.length && off.length ? pair("Output tokens, all 10 cases", avg(on, "total_tokens_out"), avg(off, "total_tokens_out"), (x) => fmtInt(Math.round(x))) : null,
      on.length && off.length ? pair("Estimated cost, all 10 cases", avg(on, "est_cost_usd"), avg(off, "est_cost_usd"), fmtUsd) : null),
    h("div", { class: "table-wrap", style: "margin-top:22px" }, h("table", {},
      h("thead", {}, h("tr", {}, ["Run", "Passed", "Raw verdict", "Final verdict", "Raw code", "Final code", "Repairs", "Mean AI time", "Tokens out", "Cost", "Judge (1 to 5)"]
        .map((x, i) => h("th", { class: i ? "num" : "" }, x)))),
      h("tbody", {}, table.map(([name, r, s]) => h("tr", {},
        h("td", {}, r ? `v2, thinking ${r.reasoning}, run ${r.run}` : "v1 (re-run on the final code)"),
        h("td", { class: "num" }, pct(s.pass_rate)), h("td", { class: "num" }, pct(s.raw_status_acc)),
        h("td", { class: "num" }, pct(s.final_status_acc)), h("td", { class: "num" }, pct(s.raw_code_acc)),
        h("td", { class: "num" }, pct(s.final_code_acc)), h("td", { class: "num" }, String(s.repairs ?? "")),
        h("td", { class: "num" }, fmtMs(s.llm_latency_ms_mean_of_llm_cases || 0)),
        h("td", { class: "num" }, fmtInt(s.total_tokens_out)), h("td", { class: "num" }, fmtUsd(s.est_cost_usd)),
        h("td", { class: "num" }, s.mean_judge_faithfulness ?? "")))))),
    h("p", { class: "panel-note", style: "margin-top:14px;margin-bottom:0" },
      "Raw code accuracy stays at 90 % because the AI puts a code on P-103's history-only heart failure every time; the verifier removes it every time, so the final score is 100 %."));
}

/* ---------------- prepared questions ---------------- */
async function loadCases() {
  try {
    const cases = await api("/demo/cases");
    $("#picks").replaceChildren(...cases.map((c) => h("button", {
      type: "button", class: "pick", title: c.query,
      onclick: () => { $("#q").value = c.query; ask(); },
    }, CASE_LABELS[c.id.slice(0, 3)] || c.id)));
  } catch { /* the page still works without the quick picks */ }
}

/* ---------------- start ---------------- */
document.addEventListener("DOMContentLoaded", () => {
  setupTabs();
  loadCases();
  $("#ask-form").addEventListener("submit", (e) => { e.preventDefault(); ask(); });
  $("#q").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(); }
  });
  // deep links for a prepared demo, e.g. /?q=Is%20CHF%20supported%20for%20P-102%3F&thinking=off  or  /?tab=metrics
  const params = new URLSearchParams(location.search);
  const form = $("#ask-form");
  if (params.get("prompt") === "v1") form.prompt.value = "v1";
  if (params.get("thinking") === "off") form.thinking.value = "off";
  if (params.get("tab") === "metrics") $("#tab-metrics").click();
  if (params.get("q")) { $("#q").value = params.get("q"); ask(); }
});
