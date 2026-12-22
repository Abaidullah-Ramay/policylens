"""Core domain types for policies, chunks, retrieval results, answers and runs.

IDs are canonical and human-readable so that ground truth can be written before chunking:

* document version: ``LV-100@v2``
* section:          ``LV-100@v2#annual-leave-entitlement``
* chunk:            ``LV-100@v2#annual-leave-entitlement:0``
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AccessTag(StrEnum):
    """Audience tag on a document. Enforced in code, never by prompt."""

    ALL = "all"
    MANAGERS = "managers"
    HR = "hr"


class Role(StrEnum):
    """Simulated requester role for the public demo (not real authentication)."""

    EMPLOYEE = "employee"
    MANAGER = "manager"
    HR_PARTNER = "hr_partner"


ROLE_ACCESS: dict[Role, frozenset[AccessTag]] = {
    Role.EMPLOYEE: frozenset({AccessTag.ALL}),
    Role.MANAGER: frozenset({AccessTag.ALL, AccessTag.MANAGERS}),
    Role.HR_PARTNER: frozenset({AccessTag.ALL, AccessTag.MANAGERS, AccessTag.HR}),
}


class DocumentStatus(StrEnum):
    PUBLISHED = "published"
    DRAFT = "draft"


class SourceFormat(StrEnum):
    MARKDOWN = "md"
    PDF = "pdf"
    TEXT = "txt"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class DocumentMetadata(_Frozen):
    """Metadata declared by a policy document (front matter or PDF header block)."""

    policy_id: str = Field(pattern=r"^[A-Z]{2,4}-\d{3}$")
    version: str = Field(pattern=r"^v\d{1,3}$")
    title: str = Field(min_length=3, max_length=200)
    family: str = Field(pattern=r"^[a-z][a-z-]{1,40}$")
    effective_from: date
    status: DocumentStatus = DocumentStatus.PUBLISHED
    access: AccessTag = AccessTag.ALL
    format: SourceFormat = SourceFormat.MARKDOWN
    owner: str = Field(default="Unknown", max_length=120)

    @property
    def doc_version_id(self) -> str:
        return f"{self.policy_id}@{self.version}"

    @property
    def version_number(self) -> int:
        return int(self.version[1:])


class Paragraph(_Frozen):
    text: str
    page: int | None = None  # 1-based page for PDF sources


class Section(_Frozen):
    doc_version_id: str
    ordinal: int
    heading: str
    slug: str
    paragraphs: tuple[Paragraph, ...]

    @property
    def section_key(self) -> str:
        return f"{self.doc_version_id}#{self.slug}"


class ParsedDocument(_Frozen):
    metadata: DocumentMetadata
    sections: tuple[Section, ...]
    source_name: str
    content_hash: str


class Chunk(_Frozen):
    """A retrievable unit: a group of consecutive paragraphs inside one section."""

    chunk_id: str
    doc_version_id: str
    policy_id: str
    version: str
    title: str
    family: str
    section_key: str
    section_heading: str
    section_ordinal: int
    paragraph_start: int  # 1-based paragraph index within the section
    paragraph_end: int
    page: int | None
    text: str
    content_hash: str
    access: AccessTag
    status: DocumentStatus
    effective_from: date
    # Derived at ingest time from the next published version of the same policy; None = open.
    effective_to: date | None = None
    # Retrieved text that looks like instructions to a model; kept as data, flagged for review.
    suspicious: bool = False

    @property
    def anchor(self) -> str:
        """Human-readable location used in citations (section, page and paragraph)."""
        para = (
            f"¶{self.paragraph_start}"
            if self.paragraph_start == self.paragraph_end
            else f"¶{self.paragraph_start}-{self.paragraph_end}"
        )
        page = f"p. {self.page}, " if self.page is not None else ""
        return f"§{self.section_ordinal} {self.section_heading} ({page}{para})"

    def embedding_text(self) -> str:
        """Text used for embeddings/BM25: a contextual header plus the chunk body."""
        return f"{self.title}. {self.section_heading}. {self.text}"

    def is_effective_on(self, as_of: date) -> bool:
        """True when this chunk's version is the published version in force on ``as_of``."""
        if self.status is not DocumentStatus.PUBLISHED:
            return False
        if self.effective_from > as_of:
            return False
        return self.effective_to is None or as_of < self.effective_to


class DocumentVersionInfo(_Frozen):
    """Catalog entry returned by the documents listing."""

    doc_version_id: str
    metadata: DocumentMetadata
    effective_to: date | None
    content_hash: str
    source_name: str
    section_count: int
    chunk_count: int
    ingested_at: str
    is_current: bool = False
    sections: tuple[str, ...] = ()


# --------------------------------------------------------------------------------------------
# Retrieval and answers
# --------------------------------------------------------------------------------------------


class ScoredChunk(BaseModel):
    """One retrieval candidate with the per-signal ranks that explain its position."""

    chunk: Chunk
    rank: int
    score: float
    vector_rank: int | None = None
    vector_score: float | None = None
    lexical_rank: int | None = None
    lexical_score: float | None = None
    fused_score: float | None = None
    rerank_score: float | None = None


class Claim(BaseModel):
    text: str = Field(min_length=1, max_length=1200)
    citations: list[str] = Field(default_factory=list, max_length=6)


class AnswerDraft(BaseModel):
    """Structured answer produced by a generator (fixture or LLM), before verification."""

    abstain: bool = False
    abstain_reason: str | None = None
    claims: list[Claim] = Field(default_factory=list, max_length=8)

    @property
    def answer_text(self) -> str:
        return " ".join(c.text.strip() for c in self.claims)


class ClaimCheck(BaseModel):
    claim: str
    citations: list[str]
    support: float
    numbers_supported: bool
    supported: bool
    problems: list[str] = Field(default_factory=list)


class VerificationReport(BaseModel):
    passed: bool
    invalid_citations: list[str] = Field(default_factory=list)
    expired_citations: list[str] = Field(default_factory=list)
    claim_checks: list[ClaimCheck] = Field(default_factory=list)

    @property
    def grounding_rate(self) -> float | None:
        if not self.claim_checks:
            return None
        return sum(c.supported for c in self.claim_checks) / len(self.claim_checks)


class Citation(BaseModel):
    label: str
    chunk_id: str
    doc_version_id: str
    policy_id: str
    version: str
    title: str
    section_key: str
    anchor: str
    effective_from: date
    effective_to: date | None
    is_current: bool
    snippet: str


class TraceStep(BaseModel):
    """A structured, externally meaningful event (never hidden model reasoning)."""

    node: str
    detail: str
    duration_ms: float
    data: dict[str, object] = Field(default_factory=dict)


class Usage(BaseModel):
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


RunStatus = Literal["answered", "abstained", "error"]
PipelineName = Literal["baseline", "advanced"]


class RunResult(BaseModel):
    run_id: str
    pipeline: PipelineName
    mode: str
    question: str
    role: Role
    as_of: date
    status: RunStatus
    answer: str
    abstain_reason: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    retrieved: list[ScoredChunk] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)
    rewrites: int = 0
    verification: VerificationReport | None = None
    trace: list[TraceStep] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    flags: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    created_at: str = ""
    config: dict[str, object] = Field(default_factory=dict)
