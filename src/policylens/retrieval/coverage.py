"""IDF-weighted coverage of question term groups by evidence tokens.

Coverage answers "how much of what was asked is present in this evidence?" Each term group is
weighted by the IDF of its head term, so a missing rare term (e.g. "dog" or "contractor") costs
far more than a missing common one (e.g. "day"). Unseen terms get the maximum IDF.
"""

from __future__ import annotations

from collections.abc import Callable, Collection

from policylens.retrieval.query import TermGroup


def group_covered(group: TermGroup, tokens: Collection[str]) -> bool:
    return any(all(tok in tokens for tok in alt) for alt in group.alternatives)


def coverage(
    groups: list[TermGroup], tokens: Collection[str], idf: Callable[[str], float]
) -> float:
    if not groups:
        return 0.0
    total = sum(idf(g.term) for g in groups)
    if total <= 0:
        return 0.0
    covered = sum(idf(g.term) for g in groups if group_covered(g, tokens))
    return covered / total


def missing_terms(groups: list[TermGroup], tokens: Collection[str]) -> list[str]:
    return [g.term for g in groups if not group_covered(g, tokens)]
