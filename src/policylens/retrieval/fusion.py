"""Weighted Reciprocal Rank Fusion.

RRF fuses by rank, not raw score, so BM25 scores (unbounded) and cosine similarities (-1..1) can
be combined without calibration. ``k`` dampens the advantage of the very top ranks; weights let
operators favour one signal (configurable via POLICYLENS_WEIGHT_LEXICAL / _VECTOR).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FusedHit:
    chunk_id: str
    fused_score: float
    vector_rank: int | None
    vector_score: float | None
    lexical_rank: int | None
    lexical_score: float | None


def reciprocal_rank_fusion(
    vector_hits: list[tuple[str, float]],
    lexical_hits: list[tuple[str, float]],
    *,
    k: int = 60,
    weight_vector: float = 1.0,
    weight_lexical: float = 1.0,
) -> list[FusedHit]:
    vec = {cid: (rank, score) for rank, (cid, score) in enumerate(vector_hits, start=1)}
    lex = {cid: (rank, score) for rank, (cid, score) in enumerate(lexical_hits, start=1)}
    fused: list[FusedHit] = []
    for cid in vec.keys() | lex.keys():
        v, lx = vec.get(cid), lex.get(cid)
        score = 0.0
        if v:
            score += weight_vector / (k + v[0])
        if lx:
            score += weight_lexical / (k + lx[0])
        fused.append(
            FusedHit(
                chunk_id=cid,
                fused_score=score,
                vector_rank=v[0] if v else None,
                vector_score=v[1] if v else None,
                lexical_rank=lx[0] if lx else None,
                lexical_score=lx[1] if lx else None,
            )
        )
    fused.sort(key=lambda h: (-h.fused_score, h.chunk_id))
    return fused
