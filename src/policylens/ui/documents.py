"""Documents page: corpus catalog with versions, status and sections; optional local upload."""

from __future__ import annotations

import streamlit as st

from policylens.ui.client import ApiError
from policylens.ui.components import get_client, mode_banner, show_api_error


def _status(doc: dict[str, object]) -> str:
    meta = doc["metadata"]
    assert isinstance(meta, dict)
    if meta["status"] == "draft":
        return "draft (never used)"
    return "in force" if doc["is_current"] else "superseded / not yet effective"


def render() -> None:
    st.title("Policy corpus")
    ready = mode_banner()
    if ready is None:
        return
    client = get_client()
    try:
        docs = client.documents()
    except ApiError as exc:
        show_api_error(exc)
        return
    if not docs:
        st.info(
            "The index is empty. Run `uv run policylens seed` and reload.", icon=":material/inbox:"
        )
        return

    in_force = sum(d["is_current"] for d in docs)
    c = st.columns(4)
    c[0].metric("Document versions", len(docs))
    c[1].metric("In force", in_force)
    c[2].metric("Sections", sum(d["section_count"] for d in docs))
    c[3].metric("Chunks", sum(d["chunk_count"] for d in docs))

    families = sorted({d["metadata"]["family"] for d in docs})
    picked = st.pills("Family", families, selection_mode="multi", default=families)
    rows = [
        {
            "document": d["doc_version_id"],
            "title": d["metadata"]["title"],
            "family": d["metadata"]["family"],
            "status": _status(d),
            "effective from": d["metadata"]["effective_from"],
            "effective to": d["effective_to"] or "",
            "access": d["metadata"]["access"],
            "format": d["metadata"]["format"],
            "sections": d["section_count"],
        }
        for d in docs
        if d["metadata"]["family"] in (picked or families)
    ]
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(
        f"Status is computed for {ready['scenario_date']}: a version is in force from its "
        "effective date until the next published version of the same policy starts."
    )

    choice = st.selectbox("Inspect a document version", [r["document"] for r in rows], index=None)
    if choice:
        try:
            detail = client.document(choice)
        except ApiError as exc:
            show_api_error(exc)
        else:
            for chunk in detail["chunks"]:
                with st.container(border=True):
                    heading = f"§{chunk['section_ordinal']} {chunk['section_heading']}"
                    st.markdown(f"**{heading}** · `{chunk['chunk_id']}`")
                    if chunk.get("suspicious"):
                        st.warning(
                            "Contains instruction-like text. It is treated as data: never "
                            "quoted as policy and cannot change permissions.",
                            icon=":material/shield:",
                        )
                    st.write(chunk["text"])
                    page = f"page {chunk['page']} · " if chunk.get("page") else ""
                    st.caption(
                        f"{page}paragraphs {chunk['paragraph_start']}–{chunk['paragraph_end']}"
                    )

    st.subheader("Add a document (local demo)")
    meta = client.meta()
    if not meta.get("allow_uploads"):
        st.caption("Uploads are disabled on this server.")
        return
    st.caption(
        "Markdown/text with YAML front matter, or a text PDF with the metadata header block "
        f"(see README). Max {meta['max_upload_bytes'] // 1000} KB. Re-uploading identical content "
        "is a no-op; changed content replaces that version's chunks."
    )
    with st.form("upload", clear_on_submit=True):
        file = st.file_uploader("Policy file", type=["md", "txt", "pdf"])
        if st.form_submit_button("Ingest", type="primary") and file is not None:
            try:
                res = client.ingest(file.name, file.getvalue())
            except ApiError as exc:
                show_api_error(exc)
            else:
                st.success(
                    f"{res['doc_version_id']}: {res['status']} ({res['chunks']} chunks, "
                    f"{res['removed_chunks']} removed)"
                )
