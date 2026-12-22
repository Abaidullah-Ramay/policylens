"""Runtime configuration.

All settings come from environment variables prefixed ``POLICYLENS_`` (or a local ``.env``).
Fixture mode is the default: it needs no credentials and makes no network calls for model
work. Live mode must be selected explicitly *and* have credentials available.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Annotated

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class LLMProvider(StrEnum):
    FIXTURE = "fixture"
    ANTHROPIC = "anthropic"


class EmbeddingProvider(StrEnum):
    HASHING = "hashing"
    SENTENCE_TRANSFORMERS = "sentence-transformers"


class RerankerKind(StrEnum):
    NONE = "none"
    LEXICAL = "lexical"
    CROSS_ENCODER = "cross-encoder"


class Settings(BaseSettings):
    """Validated application settings. Construct once per process via :func:`get_settings`."""

    model_config = SettingsConfigDict(
        env_prefix="POLICYLENS_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- paths -----------------------------------------------------------------------------
    corpus_source_dir: Path = PROJECT_ROOT / "data" / "fixtures" / "corpus"
    qa_dataset_path: Path = PROJECT_ROOT / "data" / "fixtures" / "qa" / "qa_v1.jsonl"
    runtime_dir: Path = PROJECT_ROOT / ".runtime"

    # --- scenario --------------------------------------------------------------------------
    # The fictional corpus is frozen in time; "current" policies are resolved against this date
    # so that answers and evaluation are reproducible regardless of the wall clock.
    scenario_date: date = date(2026, 4, 1)

    # --- providers ---------------------------------------------------------------------------
    llm_provider: LLMProvider = LLMProvider.FIXTURE
    embedding_provider: EmbeddingProvider = EmbeddingProvider.HASHING
    reranker: RerankerKind = RerankerKind.LEXICAL
    hashing_dim: Annotated[int, Field(ge=64, le=4096)] = 768
    st_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    st_cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"

    # Claude settings (live mode only). The key is read by the SDK from ANTHROPIC_API_KEY or an
    # `ant auth login` profile; we never log or echo it.
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    llm_model: str = "claude-opus-5-5"
    llm_effort: str = "medium"
    llm_timeout_s: Annotated[float, Field(gt=0, le=120)] = 45.0
    llm_max_retries: Annotated[int, Field(ge=0, le=3)] = 2
    # Includes adaptive-thinking tokens. Answers are short JSON, so 4k leaves ample headroom.
    llm_max_output_tokens: Annotated[int, Field(ge=256, le=32000)] = 4000
    llm_enable_fallbacks: bool = True
    # Per-run guards: hard caps on provider calls / tokens / estimated cost for one question.
    max_llm_calls_per_run: Annotated[int, Field(ge=1, le=8)] = 4
    max_tokens_per_run: Annotated[int, Field(ge=1000, le=200_000)] = 40_000
    max_cost_usd_per_run: Annotated[float, Field(gt=0, le=5)] = 0.50
    price_input_per_mtok: float = 4.0
    price_output_per_mtok: float = 20.0

    # --- retrieval -------------------------------------------------------------------------
    candidate_k: Annotated[int, Field(ge=5, le=100)] = 30
    top_k: Annotated[int, Field(ge=1, le=20)] = 10
    evidence_k: Annotated[int, Field(ge=1, le=8)] = 4
    rrf_k: Annotated[int, Field(ge=1, le=200)] = 60
    weight_lexical: Annotated[float, Field(ge=0, le=5)] = 1.0
    weight_vector: Annotated[float, Field(ge=0, le=5)] = 1.0
    max_rewrites: Annotated[int, Field(ge=0, le=2)] = 2
    # Evidence sufficiency gate (see retrieval/sufficiency.py for semantics).
    min_best_coverage: Annotated[float, Field(ge=0, le=1)] = 0.6
    min_specificity: Annotated[float, Field(ge=0, le=50)] = 3.0
    # A question is ambiguous when every one of its terms appears in at least this share of
    # policy families (chosen on dev data: answerable questions always had a term in <= 60 %).
    max_topic_spread: Annotated[float, Field(gt=0, le=1)] = 0.75

    # --- input limits ----------------------------------------------------------------------
    max_question_chars: Annotated[int, Field(ge=20, le=4000)] = 500
    max_upload_bytes: Annotated[int, Field(ge=1024, le=20_000_000)] = 2_000_000
    # Uploading is an unauthenticated mutation: fine on loopback, disable for any shared demo.
    allow_uploads: bool = True
    max_concurrent_queries: Annotated[int, Field(ge=1, le=64)] = 4

    # --- network ---------------------------------------------------------------------------
    api_host: str = "127.0.0.1"
    api_port: int = 8102
    ui_port: int = 8502
    api_base_url: str = "http://127.0.0.1:8102"

    @model_validator(mode="after")
    def _check_live_configuration(self) -> Settings:
        if self.llm_effort not in {"low", "medium", "high", "xhigh", "max"}:
            raise ValueError("POLICYLENS_LLM_EFFORT must be one of low|medium|high|xhigh|max")
        return self

    @property
    def db_path(self) -> Path:
        return self.runtime_dir / "policylens.sqlite3"

    @property
    def chroma_dir(self) -> Path:
        return self.runtime_dir / "chroma"

    @property
    def generated_corpus_dir(self) -> Path:
        return self.runtime_dir / "corpus"

    @property
    def eval_dir(self) -> Path:
        return self.runtime_dir / "eval-runs"

    @property
    def execution_mode(self) -> str:
        """Human-readable label shown in the UI and stored on every run."""
        return "live" if self.llm_provider is LLMProvider.ANTHROPIC else "fixture"


def get_settings(**overrides: object) -> Settings:
    """Build settings from the environment, with optional explicit overrides (used in tests)."""
    return Settings(**overrides)  # type: ignore[arg-type]
