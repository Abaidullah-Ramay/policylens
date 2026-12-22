from datetime import date

import pytest

from policylens.domain.filters import MetadataFilter, date_to_int
from policylens.domain.models import AccessTag, DocumentStatus, Role
from policylens.domain.text import tokenize
from policylens.retrieval.bm25 import BM25Index
from policylens.retrieval.fusion import reciprocal_rank_fusion
from policylens.retrieval.query import term_groups
from policylens.retrieval.rerank import LexicalReranker
from policylens.retrieval.sufficiency import assess_evidence
from tests.conftest import make_chunk, scored

AS_OF = date(2026, 4, 1)


def test_filter_enforces_dates_status_and_role() -> None:
    flt = MetadataFilter(as_of=AS_OF, role=Role.EMPLOYEE)
    assert flt.matches(make_chunk())
    assert not flt.matches(make_chunk(effective_to=date(2025, 1, 1)))  # superseded
    assert not flt.matches(make_chunk(effective_from=date(2026, 7, 1)))  # not yet effective
    assert not flt.matches(make_chunk(status=DocumentStatus.DRAFT))
    assert not flt.matches(make_chunk(access=AccessTag.MANAGERS))
    assert MetadataFilter(as_of=AS_OF, role=Role.MANAGER).matches(
        make_chunk(access=AccessTag.MANAGERS)
    )
    assert not MetadataFilter(as_of=AS_OF, role=Role.MANAGER).matches(
        make_chunk(access=AccessTag.HR)
    )


def test_effective_to_is_exclusive() -> None:
    chunk = make_chunk(effective_to=AS_OF)
    assert not chunk.is_effective_on(AS_OF)
    assert chunk.is_effective_on(date(2026, 3, 31))


def test_chroma_where_clause_encodes_same_predicate() -> None:
    where = MetadataFilter(as_of=AS_OF, role=Role.EMPLOYEE).to_chroma_where()
    assert {"access": {"$in": ["all"]}} in where["$and"]
    assert {"effective_to": {"$gt": 20260401}} in where["$and"]
    assert date_to_int(None) == 99991231


def test_bm25_ranks_matching_chunk_first_and_respects_predicate() -> None:
    a = make_chunk("AA-100@v1#x:0", "meal per diem is USD 75 per day")
    b = make_chunk("BB-100@v1#y:0", "laptops are refreshed every 3 years")
    index = BM25Index([a, b])
    assert index.search(tokenize("meal per diem"), 5)[0][0] == a.chunk_id
    assert index.search(tokenize("meal per diem"), 5, lambda c: c.chunk_id != a.chunk_id) == []
    assert index.idf("unseenterm") == index.max_idf > index.idf("meal")


def test_rrf_rewards_agreement_and_breaks_ties_deterministically() -> None:
    fused = reciprocal_rank_fusion([("a", 0.9), ("b", 0.8)], [("b", 9.0), ("c", 5.0)], k=60)
    assert fused[0].chunk_id == "b"
    assert fused[0].vector_rank == 2 and fused[0].lexical_rank == 1
    tie = reciprocal_rank_fusion([("y", 1.0)], [("x", 1.0)], k=60)
    assert [h.chunk_id for h in tie] == ["x", "y"]


def _idf(term: str) -> float:
    return {"vacation": 2.0, "day": 1.0}.get(term, 4.0)


def _tokens_by_id(*chunks):  # type: ignore[no-untyped-def]
    table = {c.chunk_id: set(tokenize(c.embedding_text())) for c in chunks}
    return lambda cid: table[cid]


def test_gate_accepts_covering_evidence() -> None:
    chunk = make_chunk()
    gate = assess_evidence(
        term_groups("How many vacation days per year?"),
        [scored(chunk)],
        _tokens_by_id(chunk),
        _idf,
        min_best_coverage=0.6,
        min_specificity=2.0,
    )
    assert gate.sufficient and gate.best_coverage == 1.0


def test_gate_rejects_missing_rare_term() -> None:
    chunk = make_chunk()
    gate = assess_evidence(
        term_groups("Can I bring my dog on vacation?"),
        [scored(chunk)],
        _tokens_by_id(chunk),
        _idf,
        min_best_coverage=0.6,
        min_specificity=2.0,
    )
    assert not gate.sufficient
    assert "dog" in gate.missing_terms


def test_gate_flags_vague_questions_as_ambiguous() -> None:
    gate = assess_evidence(
        term_groups("How many days?"),
        [],
        lambda _: set(),
        _idf,
        min_best_coverage=0.6,
        min_specificity=2.0,
    )
    assert not gate.sufficient and gate.reason.startswith("ambiguous")


def test_gate_flags_questions_whose_terms_name_no_topic() -> None:
    groups = term_groups("Is approval required for the vacation?")
    evidence = [scored(make_chunk(text="Vacation requires manager approval."), 1.0)]
    common = {"approval", "requir"}

    def spread(g):  # type: ignore[no-untyped-def]
        return 1.0 if g.term in common else 0.2

    kwargs = {"min_best_coverage": 0.6, "min_specificity": 0.1, "max_topic_spread": 0.75}
    tokens = lambda _: set(tokenize("vacation requires manager approval"))  # noqa: E731
    gate = assess_evidence(groups, evidence, tokens, _idf, topic_spread=spread, **kwargs)
    assert not gate.ambiguous  # "vacation" narrows the topic
    vague = term_groups("Is approval required?")
    gate = assess_evidence(vague, evidence, tokens, _idf, topic_spread=spread, **kwargs)
    assert gate.ambiguous and not gate.sufficient
    assert gate.reason.startswith("ambiguous: no term narrows")


def test_gate_reports_empty_evidence() -> None:
    gate = assess_evidence(
        term_groups("vacation carryover"),
        [],
        lambda _: set(),
        _idf,
        min_best_coverage=0.6,
        min_specificity=2.0,
    )
    assert not gate.sufficient and "no evidence" in gate.reason


def test_lexical_reranker_prefers_coverage_and_penalises_flagged_chunks() -> None:
    good = make_chunk("AA-100@v1#a:0", "vacation days per year", title="Test")
    flagged = make_chunk("AA-100@v1#b:0", "vacation days per year", suspicious=True, title="Test")
    off = make_chunk("AA-100@v1#c:0", "laptops and monitors", title="Test")
    cands = [scored(off, 1), scored(flagged, 1), scored(good, 1)]  # equal fused scores
    ranked = LexicalReranker().rerank(
        "vacation days",
        cands,
        term_groups("vacation days"),
        _tokens_by_id(good, flagged, off),
        _idf,
    )
    by_id = {c.chunk.chunk_id: c for c in ranked}
    assert ranked[0].chunk.chunk_id == good.chunk_id
    assert by_id[flagged.chunk_id].score == pytest.approx(0.8 * by_id[good.chunk_id].score)
    assert by_id[off.chunk_id].score < by_id[good.chunk_id].score
    assert [c.rank for c in ranked] == [1, 2, 3]
