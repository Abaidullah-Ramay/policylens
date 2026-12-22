"""Citation and claim verification (deterministic, provider-independent).

Checks, per claim:

* every citation label refers to evidence that was actually supplied to the generator;
* every cited chunk is a version in force on the question's ``as_of`` date;
* the claim's content words are mostly present in the cited text (``support`` >= threshold);
* every number in the claim appears in the cited text — numbers are the facts employees act on
  (days, amounts, deadlines), so an unsupported number is always a failure.

Lexical support is a conservative proxy for entailment: it catches invented numbers and
mis-citations reliably, but a paraphrase-heavy correct answer can score lower. Thresholds and
limitations are documented in docs/EVALUATION_REPORT.md.
"""

from __future__ import annotations

from datetime import date

from policylens.domain.models import AnswerDraft, ClaimCheck, ScoredChunk, VerificationReport
from policylens.domain.text import numbers_in, tokenize

MIN_SUPPORT = 0.7


def evidence_labels(evidence: list[ScoredChunk]) -> dict[str, ScoredChunk]:
    """Stable short labels (E1, E2, ...) shown to the generator instead of raw IDs."""
    return {f"E{i}": e for i, e in enumerate(evidence, start=1)}


def verify_answer(
    draft: AnswerDraft, labelled: dict[str, ScoredChunk], as_of: date
) -> VerificationReport:
    if draft.abstain:
        return VerificationReport(passed=True)
    invalid: list[str] = []
    expired: list[str] = []
    checks: list[ClaimCheck] = []
    for claim in draft.claims:
        problems: list[str] = []
        cited = []
        for label in claim.citations:
            item = labelled.get(label)
            if item is None:
                invalid.append(label)
                problems.append(f"unknown citation {label}")
                continue
            if not item.chunk.is_effective_on(as_of):
                expired.append(label)
                problems.append(f"{label} is not the version in force on {as_of.isoformat()}")
            cited.append(item.chunk)
        if not claim.citations:
            problems.append("claim has no citation")
        cited_tokens: set[str] = set()
        cited_numbers: set[str] = set()
        for chunk in cited:
            cited_tokens.update(tokenize(chunk.embedding_text()))
            cited_numbers |= numbers_in(chunk.embedding_text())
        claim_tokens = tokenize(claim.text)
        support = (
            sum(t in cited_tokens for t in claim_tokens) / len(claim_tokens)
            if claim_tokens
            else 0.0
        )
        missing_numbers = sorted(numbers_in(claim.text) - cited_numbers)
        if missing_numbers:
            problems.append(f"numbers not in cited text: {', '.join(missing_numbers)}")
        if support < MIN_SUPPORT:
            problems.append(f"low lexical support ({support:.2f} < {MIN_SUPPORT})")
        checks.append(
            ClaimCheck(
                claim=claim.text,
                citations=claim.citations,
                support=round(support, 3),
                numbers_supported=not missing_numbers,
                supported=not problems,
                problems=problems,
            )
        )
    passed = bool(checks) and all(c.supported for c in checks)
    return VerificationReport(
        passed=passed,
        invalid_citations=sorted(set(invalid)),
        expired_citations=sorted(set(expired)),
        claim_checks=checks,
    )
