"""Metrics for the demo UI: this session's questions (from the trace log) and the saved evaluation runs."""
import json
import re
from datetime import datetime
from pathlib import Path
from statistics import median

_RUN_NAME = re.compile(r"^(v\d+)_reasoning-(on|off)_run(\d+)$")
_ROW = re.compile(r"^\|\s*([a-z_]+)\s*\|\s*([^|]+?)\s*\|$")


def _p90(values: list[float]) -> float:
    if not values:
        return 0
    s = sorted(values)
    return s[min(len(s) - 1, int(round(0.9 * (len(s) - 1))))]


def _read_log(log_path: Path, since: datetime | None) -> list[dict]:
    rows = []
    if not Path(log_path).exists():
        return rows
    for line in Path(log_path).read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if since is not None:
            try:
                if datetime.fromisoformat(rec.get("ts", "")) < since:
                    continue
            except (TypeError, ValueError):
                continue
        rows.append(rec)
    return rows


def session_metrics(log_path: Path, since: datetime | None = None) -> dict:
    """Counts, timings, tokens and cost over the logged questions (optionally only those at or after `since`)."""
    rows = _read_log(log_path, since)
    llm = [r for r in rows if r.get("llm_called")]
    ai_ms = [r.get("latency_ms", {}).get("agent", 0) for r in llm if r.get("latency_ms", {}).get("agent")]
    status_counts: dict[str, int] = {}
    for r in rows:
        status_counts[r.get("status", "unknown")] = status_counts.get(r.get("status", "unknown"), 0) + 1
    tokens_out = sum(r.get("tokens_out", 0) for r in llm)
    thinking = sum(r.get("reasoning_tokens", 0) for r in llm)
    return {
        "questions": len(rows),
        "llm_answers": len(llm),
        "refused": status_counts.get("refused", 0),
        "fallbacks": status_counts.get("error_fallback", 0),
        "verifier_corrected": sum(1 for r in rows if r.get("violations")),
        "repairs": sum(r.get("repair_attempts", 0) for r in rows),
        "backup_model_used": sum(1 for r in rows if r.get("fallback_used")),
        "ai_ms_median": int(median(ai_ms)) if ai_ms else 0,
        "ai_ms_p90": int(_p90(ai_ms)),
        "tokens_in_median": int(median([r.get("tokens_in", 0) for r in llm])) if llm else 0,
        "tokens_out_median": int(median([r.get("tokens_out", 0) for r in llm])) if llm else 0,
        "thinking_share": round(thinking / tokens_out, 3) if tokens_out else 0,
        "total_cost_usd": round(sum(r.get("est_cost_usd", 0.0) for r in rows), 6),
        "status_counts": status_counts,
    }


def _value(text: str):
    text = text.strip()
    if text.endswith("%"):
        return round(float(text[:-1]) / 100, 4)
    try:
        f = float(text)
        return int(f) if f.is_integer() and "." not in text else f
    except ValueError:
        return text


def eval_metrics(eval_dir: Path) -> dict:
    """Summaries of `eval/runs/*.json` (named v2_reasoning-on_run1 etc.) and the v1 summary table."""
    eval_dir = Path(eval_dir)
    runs = []
    for f in sorted((eval_dir / "runs").glob("*.json")) if (eval_dir / "runs").is_dir() else []:
        m = _RUN_NAME.match(f.stem)
        try:
            summary = json.loads(f.read_text(encoding="utf-8")).get("summary", {})
        except (json.JSONDecodeError, ValueError):
            continue
        runs.append({"name": f.stem, "prompt": m.group(1) if m else None, "reasoning": m.group(2) if m else None,
                     "run": int(m.group(3)) if m else None, "summary": summary})
    v1: dict = {}
    md = eval_dir / "results_v1.md"
    if md.exists():
        in_summary = False
        for line in md.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                in_summary = line.strip() == "## Summary"
                continue
            row = _ROW.match(line.strip()) if in_summary else None
            if row and row.group(1) != "metric":
                v1[row.group(1)] = _value(row.group(2))
    return {"runs": runs, "v1": v1}
