"""Advanced pipeline as a bounded LangGraph state machine.

Nodes and routing::

    transform -> retrieve -> rerank -> assess
    assess   --sufficient-->        generate -> verify
    assess   --rewrites left-->     rewrite -> retrieve          (at most max_rewrites <= 2)
    assess   --exhausted/vague-->   abstain
    verify   --passed-->            finalize
    verify   --failed, live-->      generate (once, with the failed checks as feedback)
    verify   --failed again-->      keep only verified claims, or abstain

All routing decisions are plain Python over observed state (gate scores, verification results,
counters). Loops are bounded twice: by explicit counters and by LangGraph's ``recursion_limit``
as a backstop.
"""

from __future__ import annotations

import operator
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from policylens.adapters.llm import GenerationContext, Generator, RunBudget
from policylens.config import Settings
from policylens.domain.filters import MetadataFilter
from policylens.domain.models import (
    AnswerDraft,
    Claim,
    Role,
    ScoredChunk,
    TraceStep,
    VerificationReport,
)
from policylens.errors import BudgetExceededError, ProviderError
from policylens.ingestion.index import KnowledgeIndex
from policylens.orchestration.guards import focus_question
from policylens.orchestration.verification import evidence_labels, verify_answer
from policylens.retrieval.query import TermGroup, term_groups, transform_query
from policylens.retrieval.rerank import Reranker
from policylens.retrieval.retrievers import HybridRetriever
from policylens.retrieval.sufficiency import GateResult, assess_evidence

MAX_REGENERATIONS = 1
RECURSION_LIMIT = 30


class QueryState(TypedDict, total=False):
    question: str
    # The question with instruction-like sentences removed; used for retrieval, gating and
    # generation. ``question`` keeps the original for the run record.
    focus: str
    role: Role
    as_of: date
    budget: RunBudget
    groups: list[TermGroup]
    queries: list[str]
    rewrites: int
    candidates: list[ScoredChunk]
    evidence: list[ScoredChunk]
    gate: GateResult
    # Best retrieval attempt so far: a rewrite may retrieve *worse* evidence, and the run must
    # never end on a worse attempt than one it already had.
    best: tuple[GateResult, list[ScoredChunk], list[ScoredChunk], int]
    draft: AnswerDraft
    verification: VerificationReport
    regenerations: int
    feedback: str | None
    status: Literal["answered", "abstained", "error"]
    abstain_reason: str | None
    trace: Annotated[list[TraceStep], operator.add]


@dataclass
class PipelineDeps:
    settings: Settings
    index: KnowledgeIndex
    retriever: HybridRetriever
    reranker: Reranker
    generator: Generator
    supports_feedback: bool


Node = Callable[[QueryState], dict[str, Any]]


def _attempt_key(gate: GateResult) -> tuple[bool, float, float]:
    """Order retrieval attempts: sufficient first, then union coverage, then best coverage."""
    return (gate.sufficient, gate.union_coverage, gate.best_coverage)


def _traced(
    name: str, fn: Callable[[QueryState], tuple[dict[str, Any], str, dict[str, Any]]]
) -> Node:
    """Wrap a node so it records a structured trace step with timing."""

    def wrapper(state: QueryState) -> dict[str, Any]:
        start = time.perf_counter()
        update, detail, data = fn(state)
        step = TraceStep(
            node=name,
            detail=detail,
            duration_ms=round((time.perf_counter() - start) * 1000, 2),
            data=data,
        )
        return {**update, "trace": [step]}

    return wrapper


def build_advanced_graph(deps: PipelineDeps) -> Any:
    s = deps.settings
    index = deps.index

    def transform(state: QueryState) -> tuple[dict[str, Any], str, dict[str, Any]]:
        focus, removed = focus_question(state["question"])
        groups = term_groups(focus)
        query = transform_query(focus)
        return (
            {
                "focus": focus,
                "groups": groups,
                "queries": [query],
                "rewrites": 0,
                "regenerations": 0,
            },
            f"query: {query}"
            + (f" (ignored {len(removed)} instruction-like part(s))" if removed else ""),
            {"salient_terms": [g.term for g in groups], "ignored_instructions": removed},
        )

    def retrieve(state: QueryState) -> tuple[dict[str, Any], str, dict[str, Any]]:
        flt = MetadataFilter(as_of=state["as_of"], role=state["role"])
        query = state["queries"][-1]
        candidates = deps.retriever.retrieve(query, flt, s.top_k)
        return (
            {"candidates": candidates},
            f"{len(candidates)} candidates after version/access filter",
            {"query": query, "as_of": state["as_of"].isoformat(), "role": state["role"].value},
        )

    def rerank(state: QueryState) -> tuple[dict[str, Any], str, dict[str, Any]]:
        ranked = deps.reranker.rerank(
            state["focus"], state["candidates"], state["groups"], index.tokens_of, index.bm25.idf
        )
        evidence = ranked[: s.evidence_k]
        return (
            {"candidates": ranked, "evidence": evidence},
            f"{deps.reranker.name} rerank; top: {evidence[0].chunk.chunk_id if evidence else '-'}",
            {"evidence": [e.chunk.chunk_id for e in evidence]},
        )

    def assess(state: QueryState) -> tuple[dict[str, Any], str, dict[str, Any]]:
        # Flagged (instruction-like) chunks may be shown but never count as support: their
        # wording can echo an injected question and make off-topic evidence look sufficient.
        groups = [g for g in state["groups"] if not index.only_in_flagged_text(g)] or state[
            "groups"
        ]
        gate = assess_evidence(
            groups,
            [e for e in state["evidence"] if not e.chunk.suspicious],
            index.tokens_of,
            index.bm25.idf,
            min_best_coverage=s.min_best_coverage,
            min_specificity=s.min_specificity,
            topic_spread=index.topic_spread,
            max_topic_spread=s.max_topic_spread,
        )
        attempt = state["rewrites"]
        current = (gate, state["candidates"], state["evidence"], attempt)
        best = state.get("best")
        if best is not None and _attempt_key(best[0]) >= _attempt_key(gate):
            gate, candidates, evidence, kept = best
            detail = f"{gate.reason} (kept attempt {kept}; attempt {attempt} was not better)"
            update = {"gate": gate, "candidates": candidates, "evidence": evidence}
        else:
            detail, update = gate.reason, {"gate": gate, "best": current}
        return (update, detail, gate.model_dump(exclude={"reason"}) | {"attempt": attempt})

    def rewrite(state: QueryState) -> tuple[dict[str, Any], str, dict[str, Any]]:
        attempt = state["rewrites"] + 1
        try:
            query = deps.generator.rewrite(
                state["focus"], attempt, state["gate"].missing_terms, state["budget"]
            )
        except BudgetExceededError as exc:
            return (
                {"rewrites": s.max_rewrites, "abstain_reason": f"budget: {exc.message}"},
                f"rewrite skipped: {exc.message}",
                {},
            )
        return (
            {"queries": [*state["queries"], query], "rewrites": attempt},
            f"attempt {attempt}/{s.max_rewrites}: {query}",
            {"missing_terms": state["gate"].missing_terms},
        )

    def generate(state: QueryState) -> tuple[dict[str, Any], str, dict[str, Any]]:
        labelled = evidence_labels(state["evidence"])
        ctx = GenerationContext(
            question=state["focus"],
            as_of=state["as_of"].isoformat(),
            labelled=labelled,
            groups=state["groups"],
            idf=index.bm25.idf,
            feedback=state.get("feedback"),
        )
        try:
            draft = deps.generator.generate(ctx, state["budget"])
        except (ProviderError, BudgetExceededError) as exc:
            draft = AnswerDraft(abstain=True, abstain_reason=f"generation stopped: {exc.message}")
        cited = sorted({c for cl in draft.claims for c in cl.citations})
        detail = (
            f"abstained: {draft.abstain_reason}"
            if draft.abstain
            else f"{len(draft.claims)} claim(s) citing {cited}"
        )
        return ({"draft": draft, "feedback": None}, detail, {"generator": deps.generator.label})

    def verify(state: QueryState) -> tuple[dict[str, Any], str, dict[str, Any]]:
        labelled = evidence_labels(state["evidence"])
        report = verify_answer(state["draft"], labelled, state["as_of"])
        update: dict[str, Any] = {"verification": report}
        if not report.passed:
            problems = "; ".join(p for c in report.claim_checks for p in c.problems)
            if deps.supports_feedback and state["regenerations"] < MAX_REGENERATIONS:
                update.update(feedback=problems, regenerations=state["regenerations"] + 1)
            else:
                # Repair: keep only claims that passed every check; abstain if none remain.
                kept = [
                    Claim(text=c.claim, citations=c.citations)
                    for c in report.claim_checks
                    if c.supported
                ]
                update["draft"] = (
                    AnswerDraft(claims=kept)
                    if kept
                    else AnswerDraft(
                        abstain=True, abstain_reason=f"answer failed citation checks: {problems}"
                    )
                )
        detail = (
            "passed"
            if report.passed
            else "failed: " + "; ".join(p for c in report.claim_checks for p in c.problems)
        )
        return (update, detail, {"grounding_rate": report.grounding_rate})

    def finalize(state: QueryState) -> tuple[dict[str, Any], str, dict[str, Any]]:
        return ({"status": "answered", "abstain_reason": None}, "answer returned", {})

    def abstain(state: QueryState) -> tuple[dict[str, Any], str, dict[str, Any]]:
        draft = state.get("draft")
        if draft is not None and draft.abstain:
            reason = draft.abstain_reason
        else:
            reason = state.get("abstain_reason") or state["gate"].reason
        return ({"status": "abstained", "abstain_reason": reason}, f"abstained: {reason}", {})

    # --- routing (pure functions of state) -------------------------------------------------------

    def after_assess(state: QueryState) -> str:
        if state["gate"].sufficient:
            return "generate"
        gate = state["gate"]
        if gate.ambiguous:
            return "abstain"
        if state["rewrites"] < s.max_rewrites and gate.specificity >= s.min_specificity:
            return "rewrite"
        return "abstain"

    def after_rewrite(state: QueryState) -> str:
        return "abstain" if state.get("abstain_reason") else "retrieve"

    def after_verify(state: QueryState) -> str:
        if state.get("feedback"):
            return "generate"
        return "abstain" if state["draft"].abstain else "finalize"

    g: StateGraph[QueryState] = StateGraph(QueryState)
    for name, fn in [
        ("transform", transform),
        ("retrieve", retrieve),
        ("rerank", rerank),
        ("assess", assess),
        ("rewrite", rewrite),
        ("generate", generate),
        ("verify", verify),
        ("finalize", finalize),
        ("abstain", abstain),
    ]:
        g.add_node(name, _traced(name, fn))  # type: ignore[call-overload]
    g.add_edge(START, "transform")
    g.add_edge("transform", "retrieve")
    g.add_edge("retrieve", "rerank")
    g.add_edge("rerank", "assess")
    g.add_conditional_edges("assess", after_assess, ["generate", "rewrite", "abstain"])
    g.add_conditional_edges("rewrite", after_rewrite, ["retrieve", "abstain"])
    g.add_edge("generate", "verify")
    g.add_conditional_edges("verify", after_verify, ["generate", "finalize", "abstain"])
    g.add_edge("finalize", END)
    g.add_edge("abstain", END)
    return g.compile()
