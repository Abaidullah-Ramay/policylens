"""Deterministic metadata filter shared by the lexical and vector indexes.

The same predicate is expressed twice — as a Python function (BM25 path) and as a Chroma
``where`` clause (vector path). Keeping both in one object, with a consistency test, prevents
the two retrieval paths from silently disagreeing about what a user may see.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from policylens.domain.models import ROLE_ACCESS, AccessTag, Chunk, DocumentStatus, Role

OPEN_END = 99991231  # sentinel stored in the vector index for "no effective_to"


def date_to_int(value: date | None) -> int:
    """Encode a date as YYYYMMDD so Chroma can compare it with $lte/$gt."""
    return OPEN_END if value is None else value.year * 10000 + value.month * 100 + value.day


@dataclass(frozen=True, slots=True)
class MetadataFilter:
    """Only published versions in force on ``as_of`` and visible to ``role``."""

    as_of: date
    role: Role

    @property
    def allowed_access(self) -> frozenset[AccessTag]:
        return ROLE_ACCESS[self.role]

    def matches(self, chunk: Chunk) -> bool:
        return chunk.access in self.allowed_access and chunk.is_effective_on(self.as_of)

    def to_chroma_where(self) -> dict[str, Any]:
        as_of = date_to_int(self.as_of)
        return {
            "$and": [
                {"status": {"$eq": DocumentStatus.PUBLISHED.value}},
                {"access": {"$in": sorted(a.value for a in self.allowed_access)}},
                {"effective_from": {"$lte": as_of}},
                {"effective_to": {"$gt": as_of}},
            ]
        }
