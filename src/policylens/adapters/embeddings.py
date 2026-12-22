"""Embedding adapters behind one small protocol.

* :class:`HashingEmbedder` — deterministic, offline, dependency-free. It hashes stemmed unigrams
  and bigrams into a fixed-size signed vector. It is a *simulated* embedding: it captures lexical
  overlap, not meaning, and fixture-mode metrics must not be read as semantic-model quality.
* :class:`SentenceTransformerEmbedder` — a real local embedding model (optional extra
  ``local-models``). Weights are downloaded once from Hugging Face on first use.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections import Counter
from typing import Any, Protocol

from policylens.domain.text import tokenize
from policylens.errors import ProviderConfigurationError


class Embedder(Protocol):
    @property
    def model_id(self) -> str:
        """Stable identifier; also namespaces the vector collection."""
        ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder:
    def __init__(self, dim: int = 768) -> None:
        self._dim = dim

    @property
    def model_id(self) -> str:
        return f"hashing-v1-{self._dim}"

    def _features(self, text: str) -> Counter[str]:
        tokens = tokenize(text)
        feats: Counter[str] = Counter(tokens)
        for a, b in itertools.pairwise(tokens):
            feats[f"{a}_{b}"] += 1
        return feats

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for feat, count in self._features(text).items():
            digest = hashlib.blake2b(feat.encode(), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if digest[4] & 1 else -1.0
            weight = 0.5 if "_" in feat else 1.0  # bigrams count half as much as unigrams
            vec[idx] += sign * weight * (1.0 + math.log(count))
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ProviderConfigurationError(
                "POLICYLENS_EMBEDDING_PROVIDER=sentence-transformers needs the optional extra: "
                "uv sync --extra local-models"
            ) from exc
        self._model_name = model_name
        self._model: Any = SentenceTransformer(model_name, device="cpu")

    @property
    def model_id(self) -> str:
        return f"st-{self._model_name.rsplit('/', 1)[-1]}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(
            texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
        )
        return [[float(x) for x in row] for row in vectors]
