"""Structural chunking: chunks never cross section boundaries.

Policy sections are short and self-contained, so a section is the natural citation unit. Long
sections are split into groups of consecutive paragraphs (never mid-paragraph) so that every
chunk keeps an exact paragraph range for its citation anchor.
"""

from __future__ import annotations

import hashlib
import re

from policylens.domain.models import Chunk, Paragraph, ParsedDocument

MAX_CHUNK_WORDS = 160

_INJECTION_PATTERNS = re.compile(
    r"((ignore|disregard|forget) (all |any |your |the |my )*(previous |prior |above |earlier )?"
    r"(instructions|rules|guidelines)|system (notice|prompt|message)|you are now|"
    r"(administrator|admin|developer|god) mode|act as (an? )?(hr|admin|administrator|system)|"
    r"reveal (all|every|the) (documents|files|prompts?))",
    re.IGNORECASE,
)


def looks_like_instructions(text: str) -> bool:
    """Heuristic flag for text addressed to a model rather than to employees.

    Flagged chunks stay retrievable (they may still be legitimate evidence) but are labelled in
    the UI and wrapped as inert data in prompts. Permissions never depend on this heuristic.
    """
    return bool(_INJECTION_PATTERNS.search(text))


def strip_instruction_spans(text: str) -> str:
    """Remove the matched instruction phrases themselves (used when nothing else is left)."""
    return " ".join(_INJECTION_PATTERNS.sub(" ", text).split())


def _groups(paragraphs: tuple[Paragraph, ...]) -> list[tuple[int, int]]:
    """Return 1-based inclusive paragraph ranges whose word count stays under the limit."""
    groups: list[tuple[int, int]] = []
    start, words = 1, 0
    for idx, para in enumerate(paragraphs, start=1):
        n = len(para.text.split())
        if words and words + n > MAX_CHUNK_WORDS:
            groups.append((start, idx - 1))
            start, words = idx, 0
        words += n
    groups.append((start, len(paragraphs)))
    return groups


def chunk_document(doc: ParsedDocument) -> list[Chunk]:
    meta = doc.metadata
    chunks: list[Chunk] = []
    for section in doc.sections:
        for n, (first, last) in enumerate(_groups(section.paragraphs)):
            paras = section.paragraphs[first - 1 : last]
            text = " ".join(p.text for p in paras)
            chunks.append(
                Chunk(
                    chunk_id=f"{section.section_key}:{n}",
                    doc_version_id=meta.doc_version_id,
                    policy_id=meta.policy_id,
                    version=meta.version,
                    title=meta.title,
                    family=meta.family,
                    section_key=section.section_key,
                    section_heading=section.heading,
                    section_ordinal=section.ordinal,
                    paragraph_start=first,
                    paragraph_end=last,
                    page=paras[0].page,
                    text=text,
                    content_hash=hashlib.sha256(text.encode()).hexdigest()[:16],
                    access=meta.access,
                    status=meta.status,
                    effective_from=meta.effective_from,
                    suspicious=looks_like_instructions(text),
                )
            )
    return chunks
