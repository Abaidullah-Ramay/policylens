"""Request/response schemas for the HTTP API (domain models are reused for responses)."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from policylens.domain.models import Chunk, DocumentVersionInfo, Role, RunResult


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=3, max_length=4000)
    role: Role = Role.EMPLOYEE
    as_of: date | None = Field(
        default=None, description="Resolve policies in force on this date (default: scenario)"
    )
    pipeline: Literal["advanced", "baseline"] = "advanced"


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=3, max_length=4000)
    role: Role = Role.EMPLOYEE
    as_of: date | None = None


class CompareResponse(BaseModel):
    baseline: RunResult
    advanced: RunResult


class DocumentDetail(BaseModel):
    document: DocumentVersionInfo
    chunks: list[Chunk]


class ErrorBody(BaseModel):
    code: str
    message: str
    details: dict[str, object] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    error: ErrorBody


class ReadyResponse(BaseModel):
    ready: bool
    mode: str
    generator: str
    embedder: str
    reranker: str
    documents: int
    chunks: int
    vectors: int
    scenario_date: date
    problems: list[str]


class MetaResponse(BaseModel):
    mode: str
    scenario_date: date
    roles: list[str]
    max_question_chars: int
    max_rewrites: int
    allow_uploads: bool
    max_upload_bytes: int
    config: dict[str, object]
