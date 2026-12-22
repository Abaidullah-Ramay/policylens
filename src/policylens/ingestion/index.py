"""Knowledge index: ingestion use case plus the in-memory views retrieval needs.

Invariants
----------
* Ingest is idempotent: the same document version with the same content hash is a no-op, so the
  index cardinality never changes on duplicate ingest.
* A changed version replaces *all* of its old chunks (in SQLite and in Chroma) before the new
  ones are visible, so removed text can never be retrieved again.
* ``effective_to`` is derived, never trusted from the document: for each policy, a published
  version is in force until the next published version's ``effective_from``.
* SQLite is the source of truth. :meth:`KnowledgeIndex.sync_vectors` repairs Chroma after a
  crash between the two writes (they cannot share one transaction).
"""

from __future__ import annotations

import itertools
import logging
import sqlite3
import threading
from collections import Counter
from datetime import date
from typing import Literal

from pydantic import BaseModel

from policylens.adapters.embeddings import Embedder
from policylens.adapters.repository import Repository
from policylens.adapters.vector_store import ChromaVectorStore
from policylens.domain.models import (
    Chunk,
    DocumentStatus,
    DocumentVersionInfo,
    ParsedDocument,
)
from policylens.ingestion.chunker import chunk_document
from policylens.retrieval.bm25 import BM25Index
from policylens.retrieval.coverage import group_covered
from policylens.retrieval.query import TermGroup

log = logging.getLogger(__name__)


class IngestResult(BaseModel):
    doc_version_id: str
    source_name: str
    status: Literal["added", "updated", "unchanged"]
    chunks: int
    removed_chunks: int = 0


class KnowledgeIndex:
    def __init__(self, repo: Repository, embedder: Embedder, vectors: ChromaVectorStore) -> None:
        self.repo = repo
        self.embedder = embedder
        self.vectors = vectors
        self._write_lock = threading.Lock()
        self._chunks: dict[str, Chunk] = {}
        self._bm25 = BM25Index([])
        self._family_tokens: dict[str, frozenset[str]] = {}
        self._clean_tokens: frozenset[str] = frozenset()
        self._flagged_tokens: frozenset[str] = frozenset()
        self.refresh()

    # --- read views (swapped atomically; readers never see a half-built index) ---------------

    @property
    def bm25(self) -> BM25Index:
        return self._bm25

    def chunk(self, chunk_id: str) -> Chunk | None:
        return self._chunks.get(chunk_id)

    def all_chunks(self) -> list[Chunk]:
        return list(self._chunks.values())

    def refresh(self) -> None:
        chunks = self.repo.list_chunks()
        bm25 = BM25Index(chunks)
        families: dict[str, set[str]] = {}
        clean: set[str] = set()
        flagged: set[str] = set()
        for c in chunks:
            if c.status is not DocumentStatus.PUBLISHED:
                continue
            tokens = bm25.tokens_of(c.chunk_id)
            families.setdefault(c.family, set()).update(tokens)
            (flagged if c.suspicious else clean).update(tokens)
        (
            self._chunks,
            self._bm25,
            self._family_tokens,
            self._clean_tokens,
            self._flagged_tokens,
        ) = (
            {c.chunk_id: c for c in chunks},
            bm25,
            {f: frozenset(t) for f, t in families.items()},
            frozenset(clean),
            frozenset(flagged),
        )

    def only_in_flagged_text(self, group: TermGroup) -> bool:
        """True when the term occurs in published text only inside instruction-like chunks.

        Such chunks never count as support, so their vocabulary must not be demanded either:
        "Are expense receipts optional?" is answered from the receipts rule, not left waiting for
        the word "optional", which only an injected notice uses.
        """
        return group_covered(group, self._flagged_tokens) and not group_covered(
            group, self._clean_tokens
        )

    def topic_spread(self, group: TermGroup) -> float:
        """Share of policy families whose published text contains the term (1.0 = all of them).

        A term found in nearly every family ("approval", "days", "report") does not tell us
        which policy a question is about; the evidence gate uses this to detect questions that
        are ambiguous rather than unanswerable.
        """
        families = self._family_tokens
        if not families:
            return 0.0
        return sum(group_covered(group, toks) for toks in families.values()) / len(families)

    def tokens_of(self, chunk_id: str) -> Counter[str]:
        return self._bm25.tokens_of(chunk_id)

    # --- ingestion -------------------------------------------------------------------------------

    def ingest(self, doc: ParsedDocument) -> IngestResult:
        meta = doc.metadata
        with self._write_lock:
            existing = self.repo.get_document(meta.doc_version_id)
            if existing and existing.content_hash == doc.content_hash:
                return IngestResult(
                    doc_version_id=meta.doc_version_id,
                    source_name=doc.source_name,
                    status="unchanged",
                    chunks=len(self.repo.list_chunks(meta.doc_version_id)),
                )
            new_chunks = chunk_document(doc)
            # Embed before touching storage so an embedding failure leaves the index unchanged.
            embeddings = self.embedder.embed([c.embedding_text() for c in new_chunks])
            old_ids = [c.chunk_id for c in self.repo.list_chunks(meta.doc_version_id)]
            with self.repo.transaction() as conn:
                self.repo.replace_document(conn, doc, new_chunks)
                changed_versions = self._derive_effective_dates(conn, meta.policy_id)
            self.vectors.delete(old_ids)
            self.vectors.upsert(
                [self._with_effective_to(c, changed_versions) for c in new_chunks], embeddings
            )
            self._push_effective_dates(changed_versions, skip=meta.doc_version_id)
            self.refresh()
            stale = sorted(set(old_ids) - {c.chunk_id for c in new_chunks})
            log.info(
                "ingested %s (%s): %d chunks, %d removed",
                meta.doc_version_id,
                "updated" if existing else "added",
                len(new_chunks),
                len(stale),
            )
            return IngestResult(
                doc_version_id=meta.doc_version_id,
                source_name=doc.source_name,
                status="updated" if existing else "added",
                chunks=len(new_chunks),
                removed_chunks=len(stale),
            )

    def _derive_effective_dates(
        self, conn: sqlite3.Connection, policy_id: str
    ) -> dict[str, date | None]:
        """Recompute effective_to for every version of a policy; return the full mapping."""
        docs = [d for d in self.repo.list_documents() if d.metadata.policy_id == policy_id]
        published = sorted(
            (d for d in docs if d.metadata.status is DocumentStatus.PUBLISHED),
            key=lambda d: (d.metadata.effective_from, d.metadata.version_number),
        )
        mapping: dict[str, date | None] = {d.doc_version_id: None for d in docs}
        for current, nxt in itertools.pairwise(published):
            mapping[current.doc_version_id] = nxt.metadata.effective_from
        for doc_id, eff_to in mapping.items():
            self.repo.set_effective_to(conn, doc_id, eff_to)
        return mapping

    @staticmethod
    def _with_effective_to(chunk: Chunk, mapping: dict[str, date | None]) -> Chunk:
        return chunk.model_copy(update={"effective_to": mapping.get(chunk.doc_version_id)})

    def _push_effective_dates(self, mapping: dict[str, date | None], skip: str) -> None:
        for doc_id in mapping:
            if doc_id != skip:
                self.vectors.update_metadata(self.repo.list_chunks(doc_id))

    def is_consistent(self) -> bool:
        """True when every SQLite chunk has a vector in the current embedder's collection."""
        return self.vectors.count() == self.repo.count_chunks()

    def sync_vectors(self) -> dict[str, int]:
        """Make the vector index match SQLite (re-embed missing chunks, drop orphans)."""
        with self._write_lock:
            chunks = {c.chunk_id: c for c in self.repo.list_chunks()}
            in_index = self.vectors.ids()
            missing = [chunks[cid] for cid in sorted(chunks.keys() - in_index)]
            orphans = sorted(in_index - chunks.keys())
            if missing:
                self.vectors.upsert(
                    missing, self.embedder.embed([c.embedding_text() for c in missing])
                )
            self.vectors.delete(orphans)
            if chunks:
                self.vectors.update_metadata(list(chunks.values()))
            self.refresh()
            return {"embedded": len(missing), "deleted": len(orphans)}

    # --- catalog ---------------------------------------------------------------------------------

    def catalog(self, as_of: date) -> list[DocumentVersionInfo]:
        counts = Counter(c.doc_version_id for c in self._chunks.values())
        out = []
        for d in self.repo.list_documents():
            meta = d.metadata
            current = (
                meta.status is DocumentStatus.PUBLISHED
                and meta.effective_from <= as_of
                and (d.effective_to is None or as_of < d.effective_to)
            )
            out.append(
                DocumentVersionInfo(
                    doc_version_id=d.doc_version_id,
                    metadata=meta,
                    effective_to=d.effective_to,
                    content_hash=d.content_hash,
                    source_name=d.source_name,
                    section_count=len(d.section_keys),
                    chunk_count=counts.get(d.doc_version_id, 0),
                    ingested_at=d.ingested_at,
                    is_current=current,
                    sections=tuple(d.section_keys),
                )
            )
        return out
