"""Rerankers behind one protocol.

* ``none``          — keep fused order.
* ``lexical``       — deterministic: blend normalised fusion score with IDF-weighted coverage of
                      the question's term groups (default; offline).
* ``cross-encoder`` — real local cross-encoder model (optional ``local-models`` extra).

Chunks flagged as instruction-like are down-weighted, not removed: they may be legitimate
evidence, but they should not win close ties.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from typing import Any, Protocol

from policylens.domain.models import ScoredChunk
from policylens.errors import ProviderConfigurationError
from policylens.retrieval.coverage import coverage
from policylens.retrieval.query import TermGroup

SUSPICIOUS_PENALTY = 0.8


class Reranker(Protocol):
    name: str

    def rerank(
        self,
        question: str,
        candidates: list[ScoredChunk],
        groups: list[TermGroup],
        tokens_of: Callable[[str], Collection[str]],
        idf: Callable[[str], float],
    ) -> list[ScoredChunk]: ...


def _reorder(candidates: list[ScoredChunk], scores: list[float]) -> list[ScoredChunk]:
    paired = sorted(
        zip(candidates, scores, strict=True), key=lambda p: (-p[1], p[0].chunk.chunk_id)
    )
    return [
        c.model_copy(update={"rerank_score": s, "score": s, "rank": i})
        for i, (c, s) in enumerate(paired, start=1)
    ]


class NoReranker:
    name = "none"

    def rerank(
        self,
        question: str,
        candidates: list[ScoredChunk],
        groups: list[TermGroup],
        tokens_of: Callable[[str], Collection[str]],
        idf: Callable[[str], float],
    ) -> list[ScoredChunk]:
        return candidates


class LexicalReranker:
    name = "lexical"

    def __init__(self, coverage_weight: float = 0.5) -> None:
        self.coverage_weight = coverage_weight

    def rerank(
        self,
        question: str,
        candidates: list[ScoredChunk],
        groups: list[TermGroup],
        tokens_of: Callable[[str], Collection[str]],
        idf: Callable[[str], float],
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        top = max((c.fused_score or c.score) for c in candidates) or 1.0
        scores = []
        for c in candidates:
            fused_norm = (c.fused_score or c.score) / top
            cov = coverage(groups, tokens_of(c.chunk.chunk_id), idf)
            s = (1 - self.coverage_weight) * fused_norm + self.coverage_weight * cov
            scores.append(s * (SUSPICIOUS_PENALTY if c.chunk.suspicious else 1.0))
        return _reorder(candidates, scores)


class CrossEncoderReranker:
    name = "cross-encoder"

    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ProviderConfigurationError(
                "POLICYLENS_RERANKER=cross-encoder needs: uv sync --extra local-models"
            ) from exc
        self._model: Any = CrossEncoder(model_name, device="cpu")

    def rerank(
        self,
        question: str,
        candidates: list[ScoredChunk],
        groups: list[TermGroup],
        tokens_of: Callable[[str], Collection[str]],
        idf: Callable[[str], float],
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        pairs = [(question, c.chunk.embedding_text()) for c in candidates]
        raw = [float(s) for s in self._model.predict(pairs, show_progress_bar=False)]
        scores = [
            s * (SUSPICIOUS_PENALTY if c.chunk.suspicious and s > 0 else 1.0)
            for c, s in zip(candidates, raw, strict=True)
        ]
        return _reorder(candidates, scores)
