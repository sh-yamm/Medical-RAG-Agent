"""Tools the model can call. They run in Python, inside the reasoning loop; results go back to the model.

Codes come ONLY from `lookup_icd10_hcc`: LLMs are unreliable at recalling ICD-10 codes, so the verifier rejects
any code that this tool did not return during the request."""
import csv
import re
import json
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutTimeout
from pathlib import Path

from app.schemas import ToolCallRecord

DRUG_CLASSES = ["antidepressant", "loop_diuretic", "beta_blocker", "ace_inhibitor", "arni", "biguanide",
                "sglt2_inhibitor", "insulin", "statin", "anticoagulant", "bronchodilator", "any"]

TOOL_SPECS: list[dict] = [
    {"type": "function", "function": {
        "name": "lookup_icd10_hcc",
        "description": "Look up ICD-10-CM codes and CMS-HCC V28 categories for a documented condition. "
                       "This is the ONLY permitted source of codes - never write a code from memory.",
        "parameters": {"type": "object", "properties": {
            "term": {"type": "string", "description": "Condition as documented, e.g. 'chronic systolic heart failure', or an ICD-10 code"}},
            "required": ["term"]}}},
    {"type": "function", "function": {
        "name": "check_medication_history",
        "description": "Return pharmacy fill records for a patient, filtered by drug class. Use to confirm treatment "
                       "evidence (e.g. antidepressant fills for major depressive disorder).",
        "parameters": {"type": "object", "properties": {
            "patient_id": {"type": "string", "description": "e.g. P-106"},
            "drug_class": {"type": "string", "enum": DRUG_CLASSES}},
            "required": ["patient_id", "drug_class"]}}},
]


class ToolError(Exception):
    pass


def _norm(s: str) -> str:
    """Lowercase, punctuation -> space (keeps code dots), collapse whitespace: 'MDD, recurrent' == 'mdd recurrent'."""
    return " ".join(re.sub(r"[^a-z0-9.]+", " ", s.lower()).split())


class ToolRegistry:
    def __init__(self, data_dir: Path, timeout_s: float = 3.0, fault_timeout: bool = False):
        self.timeout_s = timeout_s
        self.fault_timeout = fault_timeout
        with open(Path(data_dir) / "icd10_hcc_mock.csv", encoding="utf-8") as f:
            rows = csv.DictReader(line for line in f if not line.startswith("#"))
            self.codes = [{**r, "synonyms": [_norm(s) for s in r["synonyms"].split("|") if s.strip()]}
                          for r in rows]
        claims = json.loads((Path(data_dir) / "pharmacy_claims_mock.json").read_text(encoding="utf-8"))
        self.fills: dict[str, list[dict]] = claims["fills"]
        self._pool = ThreadPoolExecutor(max_workers=4)

    # ---------------- tool implementations ----------------
    def lookup_icd10_hcc(self, term: str) -> dict:
        if self.fault_timeout:
            time.sleep(self.timeout_s * 3)
        t = _norm(term)
        if not t:
            raise ToolError("term must be non-empty")
        scored = []
        for r in self.codes:
            if t == r["icd10"].lower():
                scored.append((1000, r))
                continue
            names = [_norm(r["description"]), *r["synonyms"]]
            best = 0
            for n in names:
                if t == n:
                    best = max(best, 500 + len(n))
                elif n in t or t in n:
                    best = max(best, min(len(n), len(t)))
            if best:
                scored.append((best, r))
        scored.sort(key=lambda x: -x[0])
        return {"term": term, "matches": [
            {"icd10": r["icd10"], "description": r["description"], "hcc_v28": r["hcc_v28"] or None,
             "is_payment_hcc": r["is_payment_hcc"] == "true"} for _, r in scored[:5]],
            "note": "MOCK table - verify against the official code set"}

    def check_medication_history(self, patient_id: str, drug_class: str) -> dict:
        if drug_class not in DRUG_CLASSES:
            raise ToolError(f"drug_class must be one of {DRUG_CLASSES}")
        fills = self.fills.get(patient_id.upper())
        if fills is None:
            return {"patient_id": patient_id, "drug_class": drug_class, "fills": [], "note": "no pharmacy record for patient"}
        if drug_class != "any":
            fills = [f for f in fills if f["drug_class"] == drug_class]
        return {"patient_id": patient_id, "drug_class": drug_class, "fills": fills}

    # ---------------- dispatcher ----------------
    def run(self, name: str, arguments: str, invoked_by: str = "model") -> tuple[dict, ToolCallRecord]:
        t0 = time.perf_counter()
        fn = {"lookup_icd10_hcc": self.lookup_icd10_hcc, "check_medication_history": self.check_medication_history}.get(name)
        args: dict = {}
        try:
            if fn is None:
                raise ToolError(f"unknown tool '{name}'")
            try:
                args = json.loads(arguments or "{}")
            except json.JSONDecodeError as e:
                raise ToolError(f"arguments are not valid JSON: {e.msg}")
            if not isinstance(args, dict):
                raise ToolError("arguments must be a JSON object")
            required = {"lookup_icd10_hcc": ["term"], "check_medication_history": ["patient_id", "drug_class"]}[name]
            missing = [k for k in required if not args.get(k)]
            if missing:
                raise ToolError(f"missing required argument(s): {', '.join(missing)}")
            wrong = [k for k in required if not isinstance(args[k], str)]
            if wrong:
                raise ToolError(f"argument(s) must be strings: {', '.join(wrong)}")
            result, status = self._call_with_timeout(fn, {k: args[k] for k in required}), "ok"
        except FutTimeout:
            result, status = {"error": f"tool '{name}' timed out after {self.timeout_s}s (retried once)"}, "timeout"
        except ToolError as e:
            result, status = {"error": str(e)}, "error"
        except Exception as e:  # a tool bug must come back to the model as data, never crash the request
            result, status = {"error": f"tool '{name}' failed: {type(e).__name__}"}, "error"
        rec = ToolCallRecord(name=name, args=args if isinstance(args, dict) else {}, status=status,
                             invoked_by=invoked_by, latency_ms=int((time.perf_counter() - t0) * 1000), result=result)
        return result, rec

    def _call_with_timeout(self, fn, kwargs: dict) -> dict:
        for attempt in range(2):  # one retry
            fut = self._pool.submit(fn, **kwargs)
            try:
                return fut.result(timeout=self.timeout_s)
            except FutTimeout:
                if attempt == 1:
                    raise
        raise FutTimeout()


def codes_returned(records: list[ToolCallRecord]) -> set[str]:
    return {m["icd10"] for r in records if r.name == "lookup_icd10_hcc" and r.status == "ok"
            for m in r.result.get("matches", [])}
