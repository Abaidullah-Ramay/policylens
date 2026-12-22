"""Evidence sufficiency gate — decides answer / rewrite / abstain from observed evidence only.

Signals (all deterministic, computed from retrieved text, never from an LLM self-rating):

* ``specificity``   — total IDF of the question's salient terms. Very low means the question is
                      too vague to ground (e.g. "how many days do I get?").
* ``best_coverage`` — highest IDF-weighted term-group coverage of any single evidence chunk.
* ``union_coverage``— coverage of the union of the top evidence chunks (multi-part questions).

Sufficient when the question is specific enough and either one chunk covers enough of it, or the
evidence together covers it while one chunk still covers a meaningful share.
"""

from __future__ import annotations

from collections.abc import Callable, Collection

from pydantic import BaseModel

from policylens.domain.models import ScoredChunk
from policylens.retrieval.coverage import coverage, missing_terms
from policylens.retrieval.query import TermGroup


class GateResult(BaseModel):
    sufficient: bool
    reason: str
    # True when the question itself is underspecified: rewriting cannot fix that, so abstain.
    ambiguous: bool = False
    specificity: float
    best_coverage: float
    union_coverage: float
    missing_terms: list[str]
    salient_terms: list[str]


def assess_evidence(
    groups: list[TermGroup],
    evidence: list[ScoredChunk],
    tokens_of: Callable[[str], Collection[str]],
    idf: Callable[[str], float],
    *,
    min_best_coverage: float,
    min_specificity: float,
    union_margin: float = 0.2,
    topic_spread: Callable[[TermGroup], float] | None = None,
    max_topic_spread: float = 1.0,
) -> GateResult:
    terms = [g.term for g in groups]
    specificity = sum(idf(t) for t in terms)
    # A question can be long on rare-sounding words yet name no topic ("Is approval required?"):
    # if every term occurs across most policy families, any answer would be a guess about which
    # policy was meant, so ask the user to be specific instead.
    if (
        groups
        and topic_spread is not None
        and all(topic_spread(g) >= max_topic_spread for g in groups)
    ):
        return GateResult(
            sufficient=False,
            ambiguous=True,
            reason=(
                "ambiguous: no term narrows the question to a specific policy area "
                f"({', '.join(terms)} appear across most policies)"
            ),
            specificity=specificity,
            best_coverage=0.0,
            union_coverage=0.0,
            missing_terms=terms,
            salient_terms=terms,
        )
    if not groups or specificity < min_specificity:
        return GateResult(
            sufficient=False,
            ambiguous=True,
            reason="ambiguous: the question is too general to ground in a specific policy",
            specificity=specificity,
            best_coverage=0.0,
            union_coverage=0.0,
            missing_terms=terms,
            salient_terms=terms,
        )
    if not evidence:
        return GateResult(
            sufficient=False,
            reason="no evidence passed the version and access filters",
            specificity=specificity,
            best_coverage=0.0,
            union_coverage=0.0,
            missing_terms=terms,
            salient_terms=terms,
        )
    per_chunk = [coverage(groups, tokens_of(e.chunk.chunk_id), idf) for e in evidence]
    union_tokens: set[str] = set()
    for e in evidence:
        union_tokens.update(tokens_of(e.chunk.chunk_id))
    best, union = max(per_chunk), coverage(groups, union_tokens, idf)
    missing = missing_terms(groups, union_tokens)
    sufficient = best >= min_best_coverage or (
        union >= min_best_coverage + union_margin and best >= min_best_coverage - union_margin
    )
    reason = (
        "evidence covers the question"
        if sufficient
        else f"evidence does not cover: {', '.join(missing) or 'key parts of the question'}"
    )
    return GateResult(
        sufficient=sufficient,
        reason=reason,
        specificity=specificity,
        best_coverage=round(best, 4),
        union_coverage=round(union, 4),
        missing_terms=missing,
        salient_terms=terms,
    )
