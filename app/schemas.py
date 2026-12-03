"""Data contracts. `LLM*` models are what the model must emit (extra fields forbidden);
`QueryResponse` is what the service returns, with server-computed fields wrapped around it."""
from datetime import date
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ResponseStatus(str, Enum):
    supported = "supported"
    insufficient_evidence = "insufficient_evidence"
    not_codeable_uncertain = "not_codeable_uncertain"
    guideline_answer = "guideline_answer"
    refused = "refused"
    error_fallback = "error_fallback"


class ConditionStatus(str, Enum):
    supported = "supported"
    insufficient_evidence = "insufficient_evidence"
    not_codeable_uncertain = "not_codeable_uncertain"


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    doc_type: Literal["chart_note", "guideline"]
    patient_id: str | None = None
    dos: str | None = None
    encounter_type: str | None = None
    section: str
    text: str


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    patient_id: str | None = Field(default=None, pattern=r"^P-\d{3}$")
    dos: date | None = None
    prompt_version: Literal["v1", "v2"] = "v2"


# ---------------- model-produced ----------------
class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Meat(_Strict):
    monitor: list[str] = Field(default_factory=list)
    evaluate: list[str] = Field(default_factory=list)
    assess: list[str] = Field(default_factory=list)
    treat: list[str] = Field(default_factory=list)

    def cited(self) -> list[str]:
        return [*self.monitor, *self.evaluate, *self.assess, *self.treat]

    def coverage(self) -> float:
        return sum(bool(x) for x in (self.monitor, self.evaluate, self.assess, self.treat)) / 4


class EvidenceQuote(_Strict):
    citation: str
    quote: str


class LLMCondition(_Strict):
    condition: str
    status: ConditionStatus
    icd10_code: str | None = None
    hcc_v28: str | None = None
    meat: Meat = Field(default_factory=Meat)
    evidence_quotes: list[EvidenceQuote] = Field(default_factory=list)


class LLMAnswer(_Strict):
    status: ResponseStatus
    answer: str
    conditions: list[LLMCondition] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    self_confidence: Literal["high", "medium", "low"] = "low"


# ---------------- server-produced ----------------
class Citation(BaseModel):
    id: str
    chunk_id: str
    doc_id: str
    quote: str


class ToolCallRecord(BaseModel):
    name: str
    args: dict
    status: Literal["ok", "error", "timeout"]
    invoked_by: Literal["model", "verifier"] = "model"
    latency_ms: int = 0
    result: dict = Field(default_factory=dict)


class VerifierReport(BaseModel):
    passed: bool
    violations: list[str] = Field(default_factory=list)


class Confidence(BaseModel):
    level: Literal["high", "medium", "low"]
    score: float = Field(ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)


class HumanReview(BaseModel):
    required: bool
    reasons: list[str] = Field(default_factory=list)


class Meta(BaseModel):
    trace_id: str
    prompt_version: str
    model: str | None = None
    fallback_used: bool = False
    tokens_in: int = 0
    tokens_out: int = 0
    reasoning_tokens: int = 0
    latency_ms: dict[str, int] = Field(default_factory=dict)
    est_cost_usd: float = 0.0
    repair_attempts: int = 0
    llm_called: bool = False
    escalated: bool = False          # re-run with reasoning on after an unparseable reasoning-off run
    parse_errors: list[str] = Field(default_factory=list)


class QueryResponse(BaseModel):
    status: ResponseStatus
    answer: str
    conditions: list[LLMCondition] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    risk_flags: list[str] = Field(default_factory=list)
    verifier: VerifierReport
    confidence: Confidence
    missing_information: list[str] = Field(default_factory=list)
    human_review: HumanReview
    meta: Meta


# ---------------- demo UI trace (not part of POST /query) ----------------
class GateTrace(BaseModel):
    passed: bool
    reason: str | None = None
    patient_id: str | None = None
    best_similarity: float = 0.0
    threshold: float = 0.0
    allowed_chunks: int = 0


class ChunkTrace(BaseModel):
    label: str
    chunk_id: str
    doc_id: str
    doc_type: str
    patient_id: str | None = None
    dos: str | None = None
    encounter_type: str | None = None
    section: str
    text: str
    dense: float
    bm25: float
    rrf: float


class PipelineTrace(BaseModel):
    gate: GateTrace
    chunks: list[ChunkTrace] = Field(default_factory=list)
    context_dropped: list[str] = Field(default_factory=list)
    raw_answer: LLMAnswer | None = None
    confidence_components: dict[str, dict[str, float]] = Field(default_factory=dict)
    settings: dict = Field(default_factory=dict)
