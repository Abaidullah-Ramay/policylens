"""Ingestion invariants against real SQLite + Chroma (temp dirs)."""

from __future__ import annotations

from datetime import date

import pytest

from policylens.domain.filters import MetadataFilter
from policylens.domain.models import Role
from policylens.ingestion.parser import parse_markdown
from policylens.services.container import Services
from policylens.services.seed import seed_corpus
from tests.conftest import MD_DOC

pytestmark = pytest.mark.integration


def _ids(services: Services) -> tuple[set[str], set[str]]:
    sql = {c.chunk_id for c in services.repo.list_chunks()}
    return sql, services.index.vectors.ids()


def test_duplicate_ingest_preserves_cardinality(services: Services) -> None:
    first = seed_corpus(services.settings, services.index)
    before = _ids(services)
    second = seed_corpus(services.settings, services.index)
    assert {r.status for r in first} == {"added"}
    assert {r.status for r in second} == {"unchanged"}
    assert len(first) == 28
    assert _ids(services) == before
    assert before[0] == before[1]  # SQLite and Chroma agree


def test_changed_version_cannot_return_removed_chunks(services: Services) -> None:
    services.index.ingest(parse_markdown(MD_DOC, "t.md"))
    removed_id = "TS-900@v1#second-section:0"
    assert removed_id in _ids(services)[1]

    changed = MD_DOC.split("## 2. Second section")[0].replace("12 apples", "14 apples")
    result = services.index.ingest(parse_markdown(changed, "t.md"))
    assert result.status == "updated" and result.removed_chunks == 1

    sql, vectors = _ids(services)
    assert removed_id not in sql and removed_id not in vectors
    flt = MetadataFilter(as_of=date(2026, 4, 1), role=Role.EMPLOYEE)
    hits = services.query.ask("bananas beta paragraph", persist=False).retrieved
    assert all(h.chunk.chunk_id != removed_id for h in hits)
    vec_hits = services.index.vectors.query(
        services.index.embedder.embed(["bananas beta paragraph"])[0], 10, flt
    )
    assert removed_id not in {cid for cid, _ in vec_hits}
    assert "14 apples" in services.index.chunk("TS-900@v1#first-section:0").text  # type: ignore[union-attr]


def test_new_version_supersedes_previous_in_both_stores(services: Services) -> None:
    services.index.ingest(parse_markdown(MD_DOC, "v1.md"))
    v2 = MD_DOC.replace("version: v1", "version: v2").replace(
        "effective_from: 2025-01-01", "effective_from: 2026-01-01"
    )
    services.index.ingest(parse_markdown(v2, "v2.md"))

    old = services.index.chunk("TS-900@v1#first-section:0")
    assert old is not None and old.effective_to == date(2026, 1, 1)
    flt = MetadataFilter(as_of=date(2026, 4, 1), role=Role.EMPLOYEE)
    vec = services.index.vectors.query(services.index.embedder.embed(["alpha apples"])[0], 10, flt)
    assert {cid.split("#")[0] for cid, _ in vec} == {"TS-900@v2"}
    historical = MetadataFilter(as_of=date(2025, 6, 1), role=Role.EMPLOYEE)
    vec_hist = services.index.vectors.query(
        services.index.embedder.embed(["alpha apples"])[0], 10, historical
    )
    assert {cid.split("#")[0] for cid, _ in vec_hist} == {"TS-900@v1"}


def test_draft_versions_never_supersede_or_appear(services: Services) -> None:
    services.index.ingest(parse_markdown(MD_DOC, "v1.md"))
    draft = MD_DOC.replace("version: v1", "version: v2").replace(
        "status: published", "status: draft"
    )
    services.index.ingest(parse_markdown(draft, "v2.md"))
    assert services.index.chunk("TS-900@v1#first-section:0").effective_to is None  # type: ignore[union-attr]
    catalog = {d.doc_version_id: d for d in services.index.catalog(date(2026, 4, 1))}
    assert catalog["TS-900@v1"].is_current and not catalog["TS-900@v2"].is_current


def test_sync_repairs_vector_index(services: Services) -> None:
    seed_corpus(services.settings, services.index)
    victim = sorted(services.index.vectors.ids())[:3]
    services.index.vectors.delete(victim)
    services.index.vectors.upsert(
        [services.index.chunk(victim[0]).model_copy(update={"chunk_id": "ZZ-999@v1#orphan:0"})],  # type: ignore[union-attr]
        services.index.embedder.embed(["orphan"]),
    )
    assert services.index.sync_vectors() == {"embedded": 3, "deleted": 1}
    sql, vectors = _ids(services)
    assert sql == vectors


def test_pdf_documents_have_page_anchors(seeded: Services) -> None:
    pdf_chunks = [c for c in seeded.index.all_chunks() if c.page is not None]
    assert {c.policy_id for c in pdf_chunks} == {"LV-110", "TR-200", "RW-310", "IS-410", "CC-520"}
    assert all("p. " in c.anchor for c in pdf_chunks)


def test_switching_embedder_reembeds_on_seed(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Regression: a new embedder's collection starts empty while SQLite says 'unchanged'."""
    from policylens.services.container import build_services
    from tests.conftest import make_settings

    first = build_services(make_settings(tmp_path / "rt", hashing_dim=256))
    seed_corpus(first.settings, first.index)
    first.close()
    second = build_services(make_settings(tmp_path / "rt", hashing_dim=512))
    try:
        assert second.index.vectors.count() == 0 and not second.index.is_consistent()
        results = seed_corpus(second.settings, second.index)
        assert {r.status for r in results} == {"unchanged"}
        assert second.index.is_consistent()
    finally:
        second.close()
