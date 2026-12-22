"""Render a parsed Markdown policy into a deterministic text PDF.

Used by the seed command so that the corpus genuinely contains PDFs whose text, pages and
paragraph anchors must be recovered by the PDF parser (not copied from Markdown).
"""

from __future__ import annotations

from datetime import datetime, timezone

from fpdf import FPDF

from policylens.domain.models import ParsedDocument
from policylens.ingestion.parser import PDF_HEADER_END

# Fixed creation date keeps generated PDFs byte-for-byte reproducible.
_FIXED_CREATION = datetime(2026, 1, 1, tzinfo=timezone.utc)  # noqa: UP017


def _latin1(text: str) -> str:
    """Core PDF fonts are Latin-1; replace the few typographic characters we might use."""
    return (text.replace("—", "-").replace("–", "-").replace("’", "'").replace("“", '"')).replace(
        "”", '"'
    )


def render_pdf(doc: ParsedDocument, *, sections_per_page: int = 3) -> bytes:
    meta = doc.metadata
    pdf = FPDF(format="A4")
    pdf.set_creation_date(_FIXED_CREATION)
    pdf.set_title(_latin1(meta.title))
    pdf.set_author("Corvella Systems (fictional)")
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    pdf.set_font("Helvetica", size=10)
    header = [
        f"Policy-ID: {meta.policy_id}",
        f"Version: {meta.version}",
        f"Title: {meta.title}",
        f"Family: {meta.family}",
        f"Effective-From: {meta.effective_from.isoformat()}",
        f"Status: {meta.status.value}",
        f"Access: {meta.access.value}",
        f"Owner: {meta.owner}",
    ]
    pdf.multi_cell(0, 5, _latin1("\n".join(header)), new_x="LMARGIN", new_y="NEXT")
    pdf.multi_cell(0, 5, PDF_HEADER_END, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    for idx, section in enumerate(doc.sections):
        if idx and idx % sections_per_page == 0:
            pdf.add_page()
        pdf.set_font("Helvetica", "B", 12)
        pdf.multi_cell(
            0, 7, _latin1(f"{section.ordinal}. {section.heading}"), new_x="LMARGIN", new_y="NEXT"
        )
        pdf.set_font("Helvetica", size=11)
        for para in section.paragraphs:
            pdf.multi_cell(0, 6, _latin1(para.text), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(3)
        pdf.ln(2)
    return bytes(pdf.output())
