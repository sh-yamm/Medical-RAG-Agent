"""Run the eval set through the real pipeline and score it.

Two views per case:
  raw   = the model's validated answer BEFORE the deterministic verifier (measures the prompt)
  final = the response AFTER the verifier (measures the system)
"""
import json
from pathlib import Path
from statistics import mean

import yaml
from rich.console import Console
from rich.table import Table

from app.agent.llm_client import NvidiaChatClient
from app.config import Settings, get_settings
from app.factory import build_pipeline
from app.schemas import Chunk, LLMAnswer, QueryRequest, QueryResponse, ToolCallRecord
from eval.judge import judge_faithfulness

EVAL_DIR = Path(__file__).resolve().parent


def load_cases(path: Path = EVAL_DIR / "cases.yaml") -> list[dict]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _as_list(v) -> list:
    return v if isinstance(v, list) else [v]


def _codes_ok(case: dict, codes: list[str | None], primary: str | None) -> bool:
    if case.get("expected_no_code"):
        return not any(codes)
    if case.get("expected_codes"):
        return primary in case["expected_codes"]
    return True


def score_case(case: dict, resp: QueryResponse, raw: LLMAnswer | None) -> dict:
    expected = _as_list(case["expected_status"])
    codes = [c.icd10_code for c in resp.conditions]
    primary = resp.conditions[0].icd10_code if resp.conditions else None
    s = {
        "status_ok": resp.status.value in expected,
        "code_ok": _codes_ok(case, codes, primary),
        "citation_ok": set(case.get("expected_citation_docs", [])) <= {c.doc_id for c in resp.citations},
        "flags_ok": set(resp.risk_flags) == set(case.get("expected_flags", [])),
        "review_ok": ("expected_human_review" not in case) or resp.human_review.required == case["expected_human_review"],
        "verifier_clean": resp.verifier.passed,
    }
    if raw is None:  # refused at the gate (or failed): the raw view equals the final view
        s["raw_status_ok"], s["raw_code_ok"] = s["status_ok"], s["code_ok"]
    else:
        raw_codes = [c.icd10_code for c in raw.conditions]
        s["raw_status_ok"] = raw.status.value in expected
        s["raw_code_ok"] = _codes_ok(case, raw_codes, raw.conditions[0].icd10_code if raw.conditions else None)
    s["pass"] = all(s[k] for k in ("status_ok", "code_ok", "citation_ok", "flags_ok", "review_ok"))
    return s


def judge_sources(labelled_chunks: list[tuple[str, Chunk]], tool_calls: list[ToolCallRecord]) -> list[tuple[str, str]]:
    """What the judge sees: each cited chunk WITH its metadata header (the patient id and DOS live in metadata,
    not in the note text, so without it every correct "P-102 on 2026-03-14" reads as unsupported), plus the
    tool results the answer's codes came from."""
    out = []
    for label, ch in labelled_chunks:
        head = ", ".join(f"{k} {v}" for k, v in (("doc", ch.doc_id), ("patient", ch.patient_id), ("DOS", ch.dos),
                                                 ("encounter", ch.encounter_type), ("section", ch.section)) if v)
        out.append((label, f"({head}) {ch.text}"))
    out += [(f"TOOL {t.name}", json.dumps({"args": t.args, "result": t.result})) for t in tool_calls if t.status == "ok"]
    return out


def judge_settings(settings: Settings) -> Settings:
    return settings.model_copy(update={"llm_timeout_s": settings.judge_timeout_s})


def fill_missing_judgements(rows: list[dict], judge_fn) -> None:
    """Second pass: the free-tier judge endpoint times out intermittently (measured 10-41 s per call), so
    retry only the rows whose judgement is missing, after the main run has finished."""
    for row in rows:
        if "judge" in row and row["judge"].get("score") is None:
            row["judge"] = judge_fn(row)


def run_eval(prompt_version: str = "v2", model_override: str | None = None, judge: bool = True,
             console: Console | None = None, reasoning: bool = True) -> list[dict]:
    console = console or Console()
    settings = get_settings().model_copy(update={"llm_reasoning": reasoning})
    if model_override:
        settings = settings.model_copy(update={"llm_primary": model_override})
    pipe = build_pipeline(settings)
    judge_client = NvidiaChatClient(judge_settings(settings)) if judge else None
    rows = []
    for case in load_cases():
        req = QueryRequest(query=case["query"], patient_id=case.get("patient_id"), prompt_version=prompt_version)
        resp = pipe.query(req)
        score = score_case(case, resp, pipe.last_raw)
        row = {"id": case["id"], "query": case["query"], "expected": case["expected_status"],
               "status": resp.status.value, "raw_status": pipe.last_raw.status.value if pipe.last_raw else None,
               "codes": [c.icd10_code for c in resp.conditions],
               "raw_codes": [c.icd10_code for c in pipe.last_raw.conditions] if pipe.last_raw else [],
               "flags": resp.risk_flags, "violations": resp.verifier.violations,
               "confidence": resp.confidence.level, "model": resp.meta.model, "fallback": resp.meta.fallback_used,
               "latency_ms": resp.meta.latency_ms.get("total", 0), "tokens_in": resp.meta.tokens_in,
               "tokens_out": resp.meta.tokens_out, "cost": resp.meta.est_cost_usd,
               "repairs": resp.meta.repair_attempts, **score}
        if judge and resp.citations and resp.meta.llm_called:
            chunks = {sc.label: sc.chunk for sc in pipe.retrieve_only(req).chunks}
            cited = [(c.id, chunks[c.id]) for c in resp.citations if c.id in chunks]
            row["_judge_input"] = (resp.answer, judge_sources(cited, resp.tool_calls))
            row["judge"] = judge_faithfulness(judge_client, settings.judge_model, *row["_judge_input"])
        rows.append(row)
        console.print(f"  {'PASS' if score['pass'] else 'FAIL'}  {case['id']}: {resp.status.value}"
                      f" (raw {row['raw_status']}) flags={resp.risk_flags} {row['latency_ms']} ms")
    fill_missing_judgements(rows, lambda r: judge_faithfulness(judge_client, settings.judge_model, *r["_judge_input"]))
    for r in rows:
        r.pop("_judge_input", None)
    tag = (f"_{model_override.split('/')[-1]}" if model_override else "") + ("" if reasoning else "_no-reasoning")
    _write(rows, prompt_version, tag, settings, console)
    return rows


def _summary(rows: list[dict]) -> dict:
    judged = [r["judge"]["score"] for r in rows if r.get("judge", {}).get("score")]
    n = len(rows)
    return {
        "cases": n,
        "pass_rate": sum(r["pass"] for r in rows) / n,
        "final_status_acc": sum(r["status_ok"] for r in rows) / n,
        "raw_status_acc": sum(r["raw_status_ok"] for r in rows) / n,
        "final_code_acc": sum(r["code_ok"] for r in rows) / n,
        "raw_code_acc": sum(r["raw_code_ok"] for r in rows) / n,
        "citation_acc": sum(r["citation_ok"] for r in rows) / n,
        "flags_acc": sum(r["flags_ok"] for r in rows) / n,
        "verifier_clean_rate": sum(r["verifier_clean"] for r in rows) / n,
        "mean_judge_faithfulness": round(mean(judged), 2) if judged else None,
        "mean_latency_ms": int(mean(r["latency_ms"] for r in rows)),
        "llm_latency_ms_mean_of_llm_cases": int(mean([r["latency_ms"] for r in rows if r["tokens_in"]] or [0])),
        "total_tokens_in": sum(r["tokens_in"] for r in rows),
        "total_tokens_out": sum(r["tokens_out"] for r in rows),
        "est_cost_usd": round(sum(r["cost"] for r in rows), 5),
        "fallback_used": sum(bool(r["fallback"]) for r in rows),
        "repairs": sum(r["repairs"] for r in rows),
    }


def _write(rows, prompt_version, tag, settings, console):
    summary = _summary(rows)
    base = EVAL_DIR / f"results_{prompt_version}{tag}"
    base.with_suffix(".json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    yes = lambda b: "✅" if b else "❌"  # noqa: E731
    lines = [f"# Eval results — prompt {prompt_version}{' — ' + tag[1:] if tag else ''}", "",
             f"Generator: `{settings.llm_primary}` (fallback `{settings.llm_fallback}`), judge: `{settings.judge_model}`", "",
             "| case | expected | raw status | final status | codes | flags | status | code | cites | flags | judge | pass |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        j = r.get("judge", {}).get("score")
        lines.append(f"| {r['id']} | {r['expected']} | {r['raw_status']} | {r['status']} | {r['codes']} | {r['flags']} | "
                     f"{yes(r['status_ok'])} | {yes(r['code_ok'])} | {yes(r['citation_ok'])} | {yes(r['flags_ok'])} | "
                     f"{j if j else '-'} | {yes(r['pass'])} |")
    lines += ["", "## Summary", "", "| metric | value |", "|---|---|"]
    lines += [f"| {k} | {v:.0%} |" if isinstance(v, float) and k.endswith(("rate", "acc")) else f"| {k} | {v} |"
              for k, v in summary.items()]
    base.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    t = Table(title=f"Eval {prompt_version}{tag}")
    for col in ("metric", "value"):
        t.add_column(col)
    for k, v in summary.items():
        t.add_row(k, f"{v:.0%}" if isinstance(v, float) and k.endswith(("rate", "acc")) else str(v))
    console.print(t)
    console.print(f"Wrote {base.with_suffix('.md')} and .json")
