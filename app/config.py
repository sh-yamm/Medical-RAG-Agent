"""Runtime settings. Every tunable (models, thresholds, paths, prices) lives here, never in code."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    # --- NVIDIA endpoint ---
    nvidia_api_key: str = ""
    base_url: str = "https://integrate.api.nvidia.com/v1"
    embed_model: str = "nvidia/nemotron-3.5-embed-8b"
    embed_fallback_model: str = "nvidia/nemotron-3.5-embed-1b"
    llm_primary: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    llm_fallback: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
    judge_model: str = "mistralai/mistral-large-4-1t-a52b"

    # --- retrieval ---
    top_k_dense: int = 8
    top_k_final: int = 6
    rrf_k: int = 60
    # Measured on nemotron-3.5-embed-8b with abbreviation-expanded queries: in-corpus questions >= 0.25,
    # off-corpus <= 0.18 (lupus 0.18, sourdough 0.07). 0.22 sits between them. See docs/architecture_note.md.
    gate_tau: float = 0.22
    max_context_tokens: int = 3000

    # --- agent ---
    max_agent_turns: int = 4
    max_repairs: int = 2
    tool_timeout_s: float = 3.0
    llm_timeout_s: float = 90.0
    judge_timeout_s: float = 300.0  # measured: the 1T judge queues ~65 s even for a trivial prompt on the free tier
    llm_max_retries: int = 3
    requests_per_minute: int = 30
    llm_max_tokens: int = 4000  # reasoning tokens count against this budget
    llm_reasoning: bool = True  # False = Nemotron enable_thinking off (cost lever; see docs/task2_answers.md)

    # --- fault injection (demo of failure handling) ---
    fault_tool_timeout: bool = False
    fault_malformed_json: bool = False

    # --- paths ---
    root: Path = ROOT
    corpus_dir: Path = ROOT / "corpus"
    data_dir: Path = ROOT / "data"
    index_dir: Path = ROOT / "index"
    logs_dir: Path = ROOT / "logs"
    prompts_dir: Path = ROOT / "prompts"
    cache_dir: Path = ROOT / "cache"

    # --- illustrative list prices, USD per 1M tokens (input, output). The NVIDIA trial
    # endpoint is free; these are ASSUMPTIONS used only to estimate production cost. ---
    pricing: dict[str, tuple[float, float]] = {
        "nvidia/nemotron-3.5-super-vl-120b-a12b": (0.30, 0.90),
        "nvidia/nemotron-3.5-lightning-30b-a3b": (0.10, 0.40),
        "mistralai/mistral-large-4-1t-a52b": (2.00, 6.00),
        "nvidia/nemotron-3.5-embed-8b": (0.02, 0.0),
        "nvidia/nemotron-3.5-embed-1b": (0.01, 0.0),
    }


@lru_cache
def get_settings() -> Settings:
    return Settings()
