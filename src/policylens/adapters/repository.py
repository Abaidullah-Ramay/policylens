"""SQLite repository: the source of truth for document versions, chunks, runs and eval runs.

Chroma only stores vectors plus filterable metadata; if the two ever disagree, the catalog here
wins and the vector index is rebuilt from it. SQLite runs in WAL mode with one connection guarded
by a lock — adequate for a single-process local demo (see docs/ARCHITECTURE.md, concurrency).
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from policylens.domain.models import Chunk, DocumentMetadata, ParsedDocument, RunResult

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_version_id TEXT PRIMARY KEY,
    policy_id      TEXT NOT NULL,
    version        TEXT NOT NULL,
    metadata_json  TEXT NOT NULL,
    content_hash   TEXT NOT NULL,
    source_name    TEXT NOT NULL,
    effective_to   TEXT,
    section_keys   TEXT NOT NULL,
    ingested_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE INDEX IF NOT EXISTS ix_documents_policy ON documents(policy_id);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id       TEXT PRIMARY KEY,
    doc_version_id TEXT NOT NULL REFERENCES documents(doc_version_id) ON DELETE CASCADE,
    chunk_json     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_chunks_doc ON chunks(doc_version_id);
CREATE TABLE IF NOT EXISTS runs (
    run_id     TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    pipeline   TEXT NOT NULL,
    status     TEXT NOT NULL,
    question   TEXT NOT NULL,
    run_json   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_runs_created ON runs(created_at);
CREATE TABLE IF NOT EXISTS eval_runs (
    eval_id     TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL,
    split       TEXT NOT NULL,
    mode        TEXT NOT NULL,
    report_json TEXT NOT NULL
);
"""


class StoredDocument:
    """Lightweight row view; kept as a plain class to avoid re-validating on every read."""

    __slots__ = (
        "content_hash",
        "doc_version_id",
        "effective_to",
        "ingested_at",
        "metadata",
        "section_keys",
        "source_name",
    )

    def __init__(self, row: sqlite3.Row) -> None:
        self.doc_version_id: str = row["doc_version_id"]
        self.metadata = DocumentMetadata.model_validate_json(row["metadata_json"])
        self.content_hash: str = row["content_hash"]
        self.source_name: str = row["source_name"]
        self.effective_to: date | None = (
            date.fromisoformat(row["effective_to"]) if row["effective_to"] else None
        )
        self.section_keys: list[str] = json.loads(row["section_keys"])
        self.ingested_at: str = row["ingested_at"]


class Repository:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    # --- documents ---------------------------------------------------------------------------

    def get_document(self, doc_version_id: str) -> StoredDocument | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE doc_version_id = ?", (doc_version_id,)
            ).fetchone()
        return StoredDocument(row) if row else None

    def list_documents(self) -> list[StoredDocument]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM documents ORDER BY policy_id, version"
            ).fetchall()
        return [StoredDocument(r) for r in rows]

    def replace_document(
        self, conn: sqlite3.Connection, doc: ParsedDocument, chunks: list[Chunk]
    ) -> None:
        """Insert or fully replace one document version and its chunks (call in a transaction)."""
        meta = doc.metadata
        conn.execute("DELETE FROM documents WHERE doc_version_id = ?", (meta.doc_version_id,))
        conn.execute(
            "INSERT INTO documents (doc_version_id, policy_id, version, metadata_json,"
            " content_hash, source_name, section_keys) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                meta.doc_version_id,
                meta.policy_id,
                meta.version,
                meta.model_dump_json(),
                doc.content_hash,
                doc.source_name,
                json.dumps([s.section_key for s in doc.sections]),
            ),
        )
        conn.executemany(
            "INSERT INTO chunks (chunk_id, doc_version_id, chunk_json) VALUES (?, ?, ?)",
            [(c.chunk_id, c.doc_version_id, c.model_dump_json()) for c in chunks],
        )

    def set_effective_to(
        self, conn: sqlite3.Connection, doc_version_id: str, effective_to: date | None
    ) -> None:
        value = effective_to.isoformat() if effective_to else None
        conn.execute(
            "UPDATE documents SET effective_to = ? WHERE doc_version_id = ?",
            (value, doc_version_id),
        )

    # --- chunks ------------------------------------------------------------------------------

    def list_chunks(self, doc_version_id: str | None = None) -> list[Chunk]:
        """All chunks, with ``effective_to`` taken from the owning document row."""
        sql = (
            "SELECT c.chunk_json, d.effective_to FROM chunks c "
            "JOIN documents d ON d.doc_version_id = c.doc_version_id"
        )
        params: tuple[str, ...] = ()
        if doc_version_id:
            sql += " WHERE c.doc_version_id = ?"
            params = (doc_version_id,)
        sql += " ORDER BY c.chunk_id"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        out: list[Chunk] = []
        for row in rows:
            chunk = Chunk.model_validate_json(row["chunk_json"])
            eff_to = date.fromisoformat(row["effective_to"]) if row["effective_to"] else None
            out.append(chunk.model_copy(update={"effective_to": eff_to}))
        return out

    def count_chunks(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    # --- runs ----------------------------------------------------------------------------------

    def save_run(self, run: RunResult) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO runs (run_id, created_at, pipeline, status, question,"
                " run_json) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    run.run_id,
                    run.created_at,
                    run.pipeline,
                    run.status,
                    run.question,
                    run.model_dump_json(),
                ),
            )

    def get_run(self, run_id: str) -> RunResult | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT run_json FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        return RunResult.model_validate_json(row["run_json"]) if row else None

    def list_runs(self, limit: int = 20) -> list[dict[str, str]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT run_id, created_at, pipeline, status, question FROM runs"
                " ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    # --- eval runs -------------------------------------------------------------------------------

    def save_eval_run(
        self, eval_id: str, created_at: str, split: str, mode: str, report: dict[str, object]
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO eval_runs (eval_id, created_at, split, mode, report_json)"
                " VALUES (?, ?, ?, ?, ?)",
                (eval_id, created_at, split, mode, json.dumps(report)),
            )

    def get_eval_run(self, eval_id: str) -> dict[str, object] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT report_json FROM eval_runs WHERE eval_id = ?", (eval_id,)
            ).fetchone()
        if not row:
            return None
        report: dict[str, object] = json.loads(row["report_json"])
        return report

    def list_eval_runs(self, limit: int = 20) -> list[dict[str, str]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT eval_id, created_at, split, mode FROM eval_runs"
                " ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]
