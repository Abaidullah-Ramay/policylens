"""Retrievers: the vector-only baseline and the filtered hybrid retriever."""

from __future__ import annotations

from policylens.domain.filters import MetadataFilter
from policylens.domain.models import ScoredChunk
from policylens.domain.text import tokenize
from policylens.ingestion.index import KnowledgeIndex
from policylens.retrieval.fusion import reciprocal_rank_fusion


class VectorOnlyRetriever:
    """Naive baseline: cosine similarity only, no version/access filter, no lexical signal.

    This deliberately mirrors a typical first RAG prototype so the comparison shows what the
    advanced pipeline fixes (e.g. citing a superseded policy version).
    """

    def __init__(self, index: KnowledgeIndex) -> None:
        self.index = index

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        embedding = self.index.embedder.embed([query])[0]
        out: list[ScoredChunk] = []
        for rank, (cid, sim) in enumerate(self.index.vectors.query(embedding, k, None), start=1):
            chunk = self.index.chunk(cid)
            if chunk is not None:
                out.append(
                    ScoredChunk(
                        chunk=chunk, rank=rank, score=sim, vector_rank=rank, vector_score=sim
                    )
                )
        return out


class HybridRetriever:
    """BM25 + vector search, both pre-filtered by version/access, fused with weighted RRF."""

    def __init__(
        self,
        index: KnowledgeIndex,
        *,
        candidate_k: int,
        rrf_k: int,
        weight_vector: float,
        weight_lexical: float,
    ) -> None:
        self.index = index
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.weight_vector = weight_vector
        self.weight_lexical = weight_lexical

    def retrieve(self, query: str, flt: MetadataFilter, k: int) -> list[ScoredChunk]:
        embedding = self.index.embedder.embed([query])[0]
        vector_hits = self.index.vectors.query(embedding, self.candidate_k, flt)
        lexical_hits = self.index.bm25.search(tokenize(query), self.candidate_k, flt.matches)
        fused = reciprocal_rank_fusion(
            vector_hits,
            lexical_hits,
            k=self.rrf_k,
            weight_vector=self.weight_vector,
            weight_lexical=self.weight_lexical,
        )
        out: list[ScoredChunk] = []
        for hit in fused[:k]:
            chunk = self.index.chunk(hit.chunk_id)
            # Defence in depth: re-check the filter on the authoritative chunk record, so a stale
            # vector-index metadata row can never leak an expired or restricted chunk.
            if chunk is None or not flt.matches(chunk):
                continue
            out.append(
                ScoredChunk(
                    chunk=chunk,
                    rank=len(out) + 1,
                    score=hit.fused_score,
                    fused_score=hit.fused_score,
                    vector_rank=hit.vector_rank,
                    vector_score=hit.vector_score,
                    lexical_rank=hit.lexical_rank,
                    lexical_score=hit.lexical_score,
                )
            )
        return out
