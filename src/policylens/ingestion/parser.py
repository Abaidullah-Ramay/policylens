"""Parse policy documents (Markdown with front matter, plain text, or text PDFs).

Both formats yield the same :class:`ParsedDocument`: metadata + ordered sections of paragraphs.
Section headings are numbered lines (``## 3. Annual leave entitlement`` in Markdown,
``3. Annual leave entitlement`` in PDFs); the section slug comes from the heading text so that
ground-truth section IDs can be written before any chunking happens.

Security notes: PDFs are parsed with pypdf only (no JavaScript, no external resources), page
count is capped, and document text is never interpreted — it is data.
"""

from __future__ import annotations

import hashlib
import io
import re
from typing import Any

import yaml
from pydantic import ValidationError
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from policylens.domain.models import (
    DocumentMetadata,
    Paragraph,
    ParsedDocument,
    Section,
    SourceFormat,
)
from policylens.domain.text import slugify
from policylens.errors import DocumentParseError, UnsupportedMediaError

MAX_PDF_PAGES = 50
_MD_HEADING = re.compile(r"^##\s+(\d+\.\s+.+?)\s*$")
_PDF_HEADING = re.compile(r"^(\d{1,2}\.\s+[A-Z][^.]{1,80})$")
_HEADER_LINE = re.compile(r"^([A-Za-z][A-Za-z_-]{1,30}):\s*(.+)$")
PDF_HEADER_END = "---"


def content_hash(metadata: DocumentMetadata, sections: tuple[Section, ...]) -> str:
    """Hash of normalised metadata + text. Formatting-only changes do not change the hash."""
    h = hashlib.sha256()
    h.update(metadata.model_dump_json().encode())
    for s in sections:
        h.update(f"\x1e{s.heading}".encode())
        for p in s.paragraphs:
            h.update(f"\x1f{p.text}".encode())
    return h.hexdigest()


def _validate_metadata(raw: dict[str, Any], source_name: str) -> DocumentMetadata:
    try:
        return DocumentMetadata.model_validate(raw)
    except ValidationError as exc:
        fields = sorted({".".join(str(p) for p in e["loc"]) for e in exc.errors()})
        raise DocumentParseError(
            f"{source_name}: invalid or missing document metadata", details={"fields": fields}
        ) from exc


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _build_sections(
    doc_version_id: str, blocks: list[tuple[str, list[Paragraph]]], source_name: str
) -> tuple[Section, ...]:
    sections: list[Section] = []
    seen: set[str] = set()
    for ordinal, (heading, paragraphs) in enumerate(blocks, start=1):
        if not paragraphs:
            continue
        slug = slugify(heading)
        if slug in seen:  # keep section keys unique inside one document
            slug = f"{slug}-{ordinal}"
        seen.add(slug)
        title = re.sub(r"^\s*\d+[.)]\s*", "", heading).strip()
        sections.append(
            Section(
                doc_version_id=doc_version_id,
                ordinal=ordinal,
                heading=title,
                slug=slug,
                paragraphs=tuple(paragraphs),
            )
        )
    if not sections:
        raise DocumentParseError(f"{source_name}: no numbered sections with text were found")
    return tuple(sections)


def parse_markdown(text: str, source_name: str) -> ParsedDocument:
    """Parse Markdown (or .txt) with a YAML front-matter block delimited by ``---`` lines."""
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", text, flags=re.DOTALL)
    if not match:
        raise DocumentParseError(f"{source_name}: missing YAML front matter")
    try:
        raw_meta = yaml.safe_load(match.group(1))
    except yaml.YAMLError as exc:
        raise DocumentParseError(f"{source_name}: front matter is not valid YAML") from exc
    if not isinstance(raw_meta, dict):
        raise DocumentParseError(f"{source_name}: front matter must be a mapping")
    metadata = _validate_metadata(raw_meta, source_name)

    blocks: list[tuple[str, list[Paragraph]]] = []
    buffer: list[str] = []

    def flush() -> None:
        if blocks and buffer:
            para = _clean(" ".join(buffer))
            if para:
                blocks[-1][1].append(Paragraph(text=para))
        buffer.clear()

    for line in match.group(2).splitlines():
        heading = _MD_HEADING.match(line)
        if heading:
            flush()
            blocks.append((heading.group(1), []))
        elif not line.strip():
            flush()
        elif blocks:  # text before the first heading is ignored by design
            buffer.append(line.strip())
    flush()

    sections = _build_sections(metadata.doc_version_id, blocks, source_name)
    return ParsedDocument(
        metadata=metadata,
        sections=sections,
        source_name=source_name,
        content_hash=content_hash(metadata, sections),
    )


def _pdf_header(lines: list[str], source_name: str) -> tuple[dict[str, str], int]:
    """Read ``Key: value`` lines at the top of page 1 until the ``---`` separator."""
    raw: dict[str, str] = {}
    for idx, line in enumerate(lines):
        if line == PDF_HEADER_END:
            return raw, idx + 1
        m = _HEADER_LINE.match(line)
        if m:
            raw[m.group(1).lower().replace("-", "_")] = m.group(2).strip()
        elif line:
            break
    raise DocumentParseError(f"{source_name}: PDF is missing the metadata header block")


def parse_pdf(data: bytes, source_name: str) -> ParsedDocument:
    """Parse a text PDF produced from the documented template (see docs/ARCHITECTURE.md)."""
    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted:
            raise DocumentParseError(f"{source_name}: encrypted PDFs are not supported")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise DocumentParseError(f"{source_name}: PDF exceeds {MAX_PDF_PAGES} pages")
        pages = [p.extract_text(extraction_mode="layout") or "" for p in reader.pages]
    except PdfReadError as exc:
        raise DocumentParseError(f"{source_name}: unreadable PDF ({exc})") from exc

    first_lines = [ln.strip() for ln in pages[0].splitlines()] if pages else []
    header, body_start = _pdf_header([ln for ln in first_lines if ln], source_name)
    header.setdefault("format", SourceFormat.PDF.value)
    metadata = _validate_metadata(header, source_name)
    if not any(pages) or not "".join(pages).strip():
        raise DocumentParseError(f"{source_name}: PDF has no extractable text (scanned?)")

    blocks: list[tuple[str, list[Paragraph]]] = []
    buffer: list[str] = []

    def flush(page: int) -> None:
        if blocks and buffer:
            blocks[-1][1].append(Paragraph(text=_clean(" ".join(buffer)), page=page))
        buffer.clear()

    for page_no, page_text in enumerate(pages, start=1):
        lines = [ln.strip() for ln in page_text.splitlines()]
        if page_no == 1:
            # Skip the header block: drop non-empty lines until we've consumed body_start of them.
            consumed, start = 0, 0
            for start, ln in enumerate(lines):  # noqa: B007 - index used after loop
                if ln:
                    consumed += 1
                if consumed == body_start:
                    break
            lines = lines[start + 1 :]
        for line in lines:
            heading = _PDF_HEADING.match(line)
            if heading:
                flush(page_no)
                blocks.append((heading.group(1), []))
            elif not line:
                flush(page_no)
            elif blocks:
                buffer.append(line)
        flush(page_no)

    sections = _build_sections(metadata.doc_version_id, blocks, source_name)
    return ParsedDocument(
        metadata=metadata,
        sections=sections,
        source_name=source_name,
        content_hash=content_hash(metadata, sections),
    )


def parse_document(data: bytes, source_name: str) -> ParsedDocument:
    """Dispatch on content sniffing and extension. Only .md/.txt/.pdf are accepted."""
    lower = source_name.lower()
    if data.startswith(b"%PDF-"):
        if not lower.endswith(".pdf"):
            raise UnsupportedMediaError(f"{source_name}: PDF content with a non-.pdf name")
        return parse_pdf(data, source_name)
    if lower.endswith(".pdf"):
        raise UnsupportedMediaError(f"{source_name}: file is named .pdf but is not a PDF")
    if not lower.endswith((".md", ".markdown", ".txt")):
        raise UnsupportedMediaError(f"{source_name}: only .md, .txt and .pdf files are supported")
    if b"\x00" in data:
        raise UnsupportedMediaError(f"{source_name}: binary content is not supported")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UnsupportedMediaError(f"{source_name}: text files must be UTF-8") from exc
    return parse_markdown(text, source_name)
