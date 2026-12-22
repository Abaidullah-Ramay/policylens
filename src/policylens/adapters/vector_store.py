"""Chroma persistent vector index.

One collection per embedder (``policylens-<model_id>``) so vectors from different models are never
mixed. Chroma stores only vectors and the metadata needed for filtering; chunk text and the
catalog live in SQLite. Metadata dates are YYYYMMDD integers so ``$lte``/``$gt`` work.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from policylens.domain.filters import MetadataFilter, date_to_int
from policylens.domain.models import Chunk


def chunk_metadata(chunk: Chunk) -> dict[str, str | int | bool]:
    return {
        "doc_version_id": chunk.doc_version_id,
        "policy_id": chunk.policy_id,
        "section_key": chunk.section_key,
        "status": chunk.status.value,
        "access": chunk.access.value,
        "effective_from": date_to_int(chunk.effective_from),
        "effective_to": date_to_int(chunk.effective_to),
    }


class ChromaVectorStore:
    def __init__(self, path: Path, model_id: str) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
        )
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in model_id)
        self.collection_name = f"policylens-{safe}"[:63]
        self._col = self._client.get_or_create_collection(
            self.collection_name,
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )

    def count(self) -> int:
        return int(self._col.count())

    def ids(self) -> set[str]:
        return set(self._col.get(include=[])["ids"])

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        self._col.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,  # type: ignore[arg-type]
            metadatas=[chunk_metadata(c) for c in chunks],
        )

    def update_metadata(self, chunks: list[Chunk]) -> None:
        if chunks:
            self._col.update(
                ids=[c.chunk_id for c in chunks],
                metadatas=[chunk_metadata(c) for c in chunks],
            )

    def delete(self, chunk_ids: list[str]) -> None:
        if chunk_ids:
            self._col.delete(ids=chunk_ids)

    def query(
        self, embedding: list[float], k: int, flt: MetadataFilter | None
    ) -> list[tuple[str, float]]:
        """Return ``(chunk_id, cosine_similarity)`` best-first. ``flt=None`` means unfiltered."""
        total = self.count()
        if total == 0:
            return []
        kwargs: dict[str, Any] = {
            "query_embeddings": [embedding],
            "n_results": min(k, total),
            "include": ["distances"],
        }
        if flt is not None:
            kwargs["where"] = flt.to_chroma_where()
        result = self._col.query(**kwargs)
        ids = result["ids"][0]
        distances = (result.get("distances") or [[]])[0]
        return [(cid, 1.0 - float(d)) for cid, d in zip(ids, distances, strict=True)]
