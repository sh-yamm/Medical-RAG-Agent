"""Per-request trace log (JSONL) and cost estimation."""
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

from app.agent.llm_client import Usage
from app.ingest.phi import scrub


def estimate_cost(model: str | None, usage: Usage, pricing: dict[str, tuple[float, float]]) -> float:
    """USD estimate. completion_tokens already include reasoning tokens (OpenAI usage convention),
    so reasoning is billed at the output rate without double counting."""
    if not model or model not in pricing:
        return 0.0
    p_in, p_out = pricing[model]
    return round(usage.prompt_tokens / 1e6 * p_in + usage.completion_tokens / 1e6 * p_out, 6)


class TraceLogger:
    def __init__(self, logs_dir: Path):
        self.path = Path(logs_dir) / "traces.jsonl"
        self.lock = threading.Lock()

    def write(self, record: dict) -> None:
        record = dict(record)
        record["ts"] = datetime.now(timezone.utc).isoformat()
        if "query" in record:
            record["query"] = scrub(record["query"])[0]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
