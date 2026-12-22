"""Seed the index from the committed synthetic corpus.

Markdown sources marked ``format: pdf`` are first rendered to real PDFs under
``.runtime/corpus/`` and then ingested *through the PDF parser*, so page/paragraph anchors are
recovered from the PDF rather than copied from Markdown.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from policylens.config import Settings
from policylens.domain.models import SourceFormat
from policylens.ingestion.index import IngestResult, KnowledgeIndex
from policylens.ingestion.parser import parse_document, parse_markdown
from policylens.ingestion.pdf_render import render_pdf


def corpus_files(source_dir: Path) -> list[Path]:
    return sorted(source_dir.glob("*.md"))


def corpus_version(source_dir: Path) -> str:
    """Short hash of all corpus source files: identifies the dataset version in eval reports."""
    h = hashlib.sha256()
    for path in corpus_files(source_dir):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:12]


def seed_corpus(settings: Settings, index: KnowledgeIndex) -> list[IngestResult]:
    """Ingest every corpus file (idempotent), then reconcile the vector index with SQLite.

    The reconcile step matters when the embedder changes: SQLite content hashes are unchanged,
    so ingest is a no-op, but the new embedder's collection starts empty and must be filled.
    """
    out_dir = settings.generated_corpus_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[IngestResult] = []
    for path in corpus_files(settings.corpus_source_dir):
        source = parse_markdown(path.read_text(encoding="utf-8"), path.name)
        if source.metadata.format is SourceFormat.PDF:
            pdf_path = out_dir / f"{path.stem}.pdf"
            pdf_path.write_bytes(render_pdf(source))
            doc = parse_document(pdf_path.read_bytes(), pdf_path.name)
        else:
            doc = source
        results.append(index.ingest(doc))
    index.sync_vectors()
    return results
