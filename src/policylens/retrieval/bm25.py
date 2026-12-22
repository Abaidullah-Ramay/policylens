"""Okapi BM25 over chunk text.

Implemented in ~60 lines instead of adding a dependency: the corpus is small, the scoring must
be deterministic and inspectable, and the IDF table is reused by the sufficiency gate and the
reranker so that "how specific is this term" means the same thing everywhere.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable

from policylens.domain.models import Chunk
from policylens.domain.text import tokenize


class BM25Index:
    def __init__(self, chunks: Iterable[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._chunks: dict[str, Chunk] = {}
        self._tf: dict[str, Counter[str]] = {}
        self._len: dict[str, int] = {}
        df: Counter[str] = Counter()
        for chunk in chunks:
            tokens = tokenize(chunk.embedding_text())
            self._chunks[chunk.chunk_id] = chunk
            self._tf[chunk.chunk_id] = Counter(tokens)
            self._len[chunk.chunk_id] = len(tokens)
            df.update(set(tokens))
        self.n_docs = len(self._chunks)
        self._avgdl = (sum(self._len.values()) / self.n_docs) if self.n_docs else 0.0
        self._idf = {t: self._idf_value(d) for t, d in df.items()}
        self.max_idf = self._idf_value(0)

    def _idf_value(self, df: int) -> float:
        return math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def idf(self, term: str) -> float:
        """IDF of a stemmed term; unseen terms get the maximum (they are maximally specific)."""
        return self._idf.get(term, self.max_idf)

    def tokens_of(self, chunk_id: str) -> Counter[str]:
        return self._tf.get(chunk_id, Counter())

    def search(
        self, query_tokens: list[str], k: int, predicate: Callable[[Chunk], bool] | None = None
    ) -> list[tuple[str, float]]:
        if not self.n_docs or not query_tokens:
            return []
        q = Counter(query_tokens)
        scores: list[tuple[str, float]] = []
        for cid, tf in self._tf.items():
            if predicate is not None and not predicate(self._chunks[cid]):
                continue
            norm = self.k1 * (1 - self.b + self.b * self._len[cid] / (self._avgdl or 1.0))
            score = 0.0
            for term, qcount in q.items():
                f = tf.get(term)
                if f:
                    score += qcount * self.idf(term) * f * (self.k1 + 1) / (f + norm)
            if score > 0:
                scores.append((cid, score))
        scores.sort(key=lambda item: (-item[1], item[0]))  # chunk_id tiebreak = deterministic
        return scores[:k]
