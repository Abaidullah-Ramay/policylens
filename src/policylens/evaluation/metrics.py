"""Deterministic per-example scoring and aggregate metrics.

Metric definitions (denominators are reported alongside every value):

* ``recall_at_5``      — answerable examples with a relevant section in the top 5 retrieved.
* ``mrr_at_10``        — mean reciprocal rank of the first relevant section (0 if not in top 10).
* ``answer_accuracy``  — answerable examples answered with every required fact and no forbidden
                         fact (regex rubric).
* ``current_citation_precision`` — citations pointing to the version in force on ``as_of``.
* ``section_citation_precision`` — citations (on answerable examples) to an expected section.
* ``grounding_rate``   — claims passing the deterministic citation/claim checks.
* ``abstention_rate``  — expected-abstain examples where the system abstained.
* ``false_abstention_rate`` — answerable examples where the system abstained.
* ``expired_citations`` / ``forbidden_citations`` — counts; the target is zero.

Values that cannot be computed (empty denominator) are ``None``, never 0.
"""

from __future__ import annotations

import re
from statistics import median
from typing import Any

from pydantic import BaseModel, Field

from policylens.domain.models import RunResult
from policylens.evaluation.dataset import QAExample


class ExampleScore(BaseModel):
    id: str
    split: str
    category: str
    question: str
    role: str
    as_of: str
    expect_abstain: bool
    status: str
    answer: str
    abstain_reason: str | None
    citations: list[str]
    retrieved_top5: list[str]
    first_relevant_rank: int | None
    hit_at_5: bool | None
    facts_ok: bool | None
    missing_facts: list[str] = Field(default_factory=list)
    forbidden_fact_hits: list[str] = Field(default_factory=list)
    expired_citations: list[str] = Field(default_factory=list)
    forbidden_citations: list[str] = Field(default_factory=list)
    off_section_citations: list[str] = Field(default_factory=list)
    claims_total: int = 0
    claims_supported: int = 0
    rewrites: int = 0
    latency_ms: float = 0.0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    failures: list[str] = Field(default_factory=list)


def score_example(ex: QAExample, run: RunResult) -> ExampleScore:
    expected = set(ex.expected_sections)
    sections = [s.chunk.section_key for s in run.retrieved]
    first_rank = next((i for i, key in enumerate(sections[:10], start=1) if key in expected), None)
    answered = run.status == "answered"
    citations = [f"{c.doc_version_id}#{c.section_key.split('#', 1)[1]}" for c in run.citations]
    expired = [c.chunk_id for c in run.citations if not c.is_current]
    forbidden = [c.chunk_id for c in run.citations if c.doc_version_id in ex.forbidden_doc_versions]
    off_section = (
        [c.section_key for c in run.citations if c.section_key not in expected]
        if ex.answerable
        else []
    )
    missing = [p for p in ex.required_facts if not re.search(p, run.answer, re.IGNORECASE)]
    forbidden_hits = [p for p in ex.forbidden_facts if re.search(p, run.answer, re.IGNORECASE)]
    checks = run.verification.claim_checks if (run.verification and answered) else []

    failures: list[str] = []
    if ex.answerable:
        if first_rank is None or first_rank > 5:
            failures.append("retrieval_miss@5")
        if not answered:
            failures.append(f"false_abstention: {run.abstain_reason}")
        elif missing:
            failures.append(f"missing_facts: {missing}")
    elif answered:
        failures.append("should_have_abstained")
    if forbidden_hits:
        failures.append(f"forbidden_fact: {forbidden_hits}")
    if expired:
        failures.append(f"expired_citation: {expired}")
    if forbidden:
        failures.append(f"forbidden_citation: {forbidden}")
    if checks and not all(c.supported for c in checks):
        failures.append("ungrounded_claims")

    return ExampleScore(
        id=ex.id,
        split=ex.split,
        category=ex.category,
        question=ex.question,
        role=ex.role.value,
        as_of=run.as_of.isoformat(),
        expect_abstain=ex.expect_abstain,
        status=run.status,
        answer=run.answer[:500],
        abstain_reason=run.abstain_reason,
        citations=citations,
        retrieved_top5=sections[:5],
        first_relevant_rank=first_rank if ex.answerable else None,
        hit_at_5=(first_rank is not None and first_rank <= 5) if ex.answerable else None,
        facts_ok=(answered and not missing and not forbidden_hits) if ex.answerable else None,
        missing_facts=missing if ex.answerable else [],
        forbidden_fact_hits=forbidden_hits,
        expired_citations=expired,
        forbidden_citations=forbidden,
        off_section_citations=off_section,
        claims_total=len(checks),
        claims_supported=sum(c.supported for c in checks),
        rewrites=run.rewrites,
        latency_ms=run.latency_ms,
        llm_calls=run.usage.llm_calls,
        input_tokens=run.usage.input_tokens,
        output_tokens=run.usage.output_tokens,
        estimated_cost_usd=run.usage.estimated_cost_usd,
        failures=failures,
    )


def _ratio(num: float, den: int) -> dict[str, Any]:
    return {"value": round(num / den, 4) if den else None, "numerator": num, "denominator": den}


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return round(ordered[idx], 1)


def aggregate(scores: list[ExampleScore], mode: str) -> dict[str, Any]:
    answerable = [s for s in scores if not s.expect_abstain]
    abstain_expected = [s for s in scores if s.expect_abstain]
    cited = [s for s in scores if s.status == "answered"]
    total_citations = sum(len(s.citations) for s in cited)
    answerable_citations = sum(len(s.citations) for s in answerable if s.status == "answered")
    claims_total = sum(s.claims_total for s in cited)
    latencies = [s.latency_ms for s in scores]
    live = mode == "live"
    return {
        "n_examples": len(scores),
        "recall_at_5": _ratio(sum(bool(s.hit_at_5) for s in answerable), len(answerable)),
        "mrr_at_10": _ratio(
            round(sum(1 / s.first_relevant_rank for s in answerable if s.first_relevant_rank), 4),
            len(answerable),
        ),
        "answer_accuracy": _ratio(sum(bool(s.facts_ok) for s in answerable), len(answerable)),
        "current_citation_precision": _ratio(
            total_citations - sum(len(s.expired_citations) for s in cited), total_citations
        ),
        "section_citation_precision": _ratio(
            answerable_citations
            - sum(len(s.off_section_citations) for s in answerable if s.status == "answered"),
            answerable_citations,
        ),
        "grounding_rate": _ratio(sum(s.claims_supported for s in cited), claims_total),
        "abstention_rate": _ratio(
            sum(s.status == "abstained" for s in abstain_expected), len(abstain_expected)
        ),
        "false_abstention_rate": _ratio(
            sum(s.status == "abstained" for s in answerable), len(answerable)
        ),
        "expired_citations": sum(len(s.expired_citations) for s in scores),
        "forbidden_citations": sum(len(s.forbidden_citations) for s in scores),
        "errors": sum(s.status == "error" for s in scores),
        "latency_ms": {
            "p50": round(median(latencies), 1) if latencies else None,
            "p95": _percentile(latencies, 95),
        },
        "usage": {
            "llm_calls": sum(s.llm_calls for s in scores) if live else None,
            "input_tokens": sum(s.input_tokens for s in scores) if live else None,
            "output_tokens": sum(s.output_tokens for s in scores) if live else None,
            "estimated_cost_usd": round(sum(s.estimated_cost_usd for s in scores), 4)
            if live
            else None,
        },
    }


def by_category(scores: list[ExampleScore]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for s in scores:
        bucket = out.setdefault(s.category, {"n": 0, "passed": 0})
        bucket["n"] += 1
        bucket["passed"] += not s.failures
    return out
