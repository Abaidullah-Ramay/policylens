"""Question-answering use case: advanced graph, vector-only baseline and side-by-side compare."""

from __future__ import annotations

import logging
import time
import uuid
from datetime import UTC, date, datetime
from typing import Any

from policylens.adapters.llm import GenerationContext, Generator, RunBudget
from policylens.adapters.repository import Repository
from policylens.config import Settings
from policylens.domain.models import (
    AnswerDraft,
    Citation,
    PipelineName,
    Role,
    RunResult,
    ScoredChunk,
    TraceStep,
)
from policylens.errors import BudgetExceededError, IndexNotReadyError, ProviderError
from policylens.ingestion.index import KnowledgeIndex
from policylens.orchestration.graph import RECURSION_LIMIT
from policylens.orchestration.guards import redact, sanitize_question
from policylens.orchestration.verification import evidence_labels, verify_answer
from policylens.retrieval.query import term_groups
from policylens.retrieval.retrievers import VectorOnlyRetriever

log = logging.getLogger(__name__)


def build_citations(
    draft: AnswerDraft, labelled: dict[str, ScoredChunk], as_of: date
) -> list[Citation]:
    out: list[Citation] = []
    seen: set[str] = set()
    for claim in draft.claims:
        for label in claim.citations:
            item = labelled.get(label)
            if item is None or label in seen:
                continue
            seen.add(label)
            c = item.chunk
            out.append(
                Citation(
                    label=label,
                    chunk_id=c.chunk_id,
                    doc_version_id=c.doc_version_id,
                    policy_id=c.policy_id,
                    version=c.version,
                    title=c.title,
                    section_key=c.section_key,
                    anchor=c.anchor,
                    effective_from=c.effective_from,
                    effective_to=c.effective_to,
                    is_current=c.is_effective_on(as_of),
                    snippet=c.text[:400],
                )
            )
    return out


class QueryService:
    def __init__(
        self,
        *,
        settings: Settings,
        repo: Repository,
        index: KnowledgeIndex,
        generator: Generator,
        graph: Any,
        baseline: VectorOnlyRetriever,
        reranker_name: str,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.index = index
        self.generator = generator
        self.graph = graph
        self.baseline = baseline
        self.reranker_name = reranker_name

    def config_snapshot(self, pipeline: PipelineName) -> dict[str, object]:
        s = self.settings
        common: dict[str, object] = {
            "mode": s.execution_mode,
            "generator": self.generator.label,
            "embedder": self.index.embedder.model_id,
            "evidence_k": s.evidence_k,
        }
        if pipeline == "baseline":
            return {**common, "retrieval": "vector-only, unfiltered", "top_k": s.top_k}
        return {
            **common,
            "retrieval": "hybrid bm25+vector, version/access pre-filter",
            "fusion": f"weighted RRF k={s.rrf_k} wv={s.weight_vector} wl={s.weight_lexical}",
            "reranker": self.reranker_name,
            "candidate_k": s.candidate_k,
            "top_k": s.top_k,
            "max_rewrites": s.max_rewrites,
            "min_best_coverage": s.min_best_coverage,
            "min_specificity": s.min_specificity,
            "max_topic_spread": s.max_topic_spread,
        }

    def _ensure_ready(self) -> None:
        if not self.index.all_chunks():
            raise IndexNotReadyError("the index is empty; run `policylens seed` first")

    def ask(
        self,
        question: str,
        *,
        role: Role = Role.EMPLOYEE,
        as_of: date | None = None,
        pipeline: PipelineName = "advanced",
        persist: bool = True,
    ) -> RunResult:
        self._ensure_ready()
        text, flags = sanitize_question(question, self.settings.max_question_chars)
        as_of = as_of or self.settings.scenario_date
        start = time.perf_counter()
        if pipeline == "advanced":
            run = self._run_advanced(text, role, as_of)
        else:
            run = self._run_baseline(text, role, as_of)
        run.flags = sorted({*run.flags, *flags})
        run.latency_ms = round((time.perf_counter() - start) * 1000, 1)
        log.info(
            "run %s pipeline=%s status=%s latency_ms=%.0f q=%r",
            run.run_id,
            pipeline,
            run.status,
            run.latency_ms,
            redact(text)[:120],
        )
        if persist:
            self.repo.save_run(run)
        return run

    def compare(
        self, question: str, *, role: Role = Role.EMPLOYEE, as_of: date | None = None
    ) -> dict[str, RunResult]:
        return {
            "baseline": self.ask(question, role=role, as_of=as_of, pipeline="baseline"),
            "advanced": self.ask(question, role=role, as_of=as_of, pipeline="advanced"),
        }

    def _new_run(self, pipeline: PipelineName, question: str, role: Role, as_of: date) -> RunResult:
        return RunResult(
            run_id=str(uuid.uuid4()),
            pipeline=pipeline,
            mode=self.settings.execution_mode,
            question=question,
            role=role,
            as_of=as_of,
            status="error",
            answer="",
            created_at=datetime.now(UTC).isoformat(timespec="milliseconds"),
            config=self.config_snapshot(pipeline),
        )

    def _run_advanced(self, question: str, role: Role, as_of: date) -> RunResult:
        run = self._new_run("advanced", question, role, as_of)
        budget = RunBudget.from_settings(self.settings)
        state = self.graph.invoke(
            {"question": question, "role": role, "as_of": as_of, "budget": budget, "trace": []},
            config={"recursion_limit": RECURSION_LIMIT},
        )
        draft: AnswerDraft = state.get("draft") or AnswerDraft(abstain=True)
        labelled = evidence_labels(state.get("evidence", []))
        run.status = state.get("status", "error")
        run.abstain_reason = state.get("abstain_reason")
        run.answer = draft.answer_text if run.status == "answered" else ""
        run.citations = build_citations(draft, labelled, as_of) if run.status == "answered" else []
        run.retrieved = state.get("candidates", [])
        run.queries = state.get("queries", [])
        run.rewrites = state.get("rewrites", 0)
        run.verification = state.get("verification")
        run.trace = state.get("trace", [])
        run.usage = budget.usage
        return run

    def _run_baseline(self, question: str, role: Role, as_of: date) -> RunResult:
        """Vector-only retrieval, no filters, no gate, no rewrite — always tries to answer.

        Verification is computed for *reporting only*; it does not change the baseline answer.
        """
        run = self._new_run("baseline", question, role, as_of)
        budget = RunBudget.from_settings(self.settings)
        t0 = time.perf_counter()
        retrieved = self.baseline.retrieve(question, self.settings.top_k)
        evidence = retrieved[: self.settings.evidence_k]
        t1 = time.perf_counter()
        labelled = evidence_labels(evidence)
        ctx = GenerationContext(
            question=question,
            as_of=as_of.isoformat(),
            labelled=labelled,
            groups=term_groups(question),
            idf=self.index.bm25.idf,
        )
        try:
            draft = self.generator.generate(ctx, budget)
        except (ProviderError, BudgetExceededError) as exc:
            draft = AnswerDraft(abstain=True, abstain_reason=f"generation stopped: {exc.message}")
        t2 = time.perf_counter()
        run.status = "abstained" if draft.abstain else "answered"
        run.abstain_reason = draft.abstain_reason if draft.abstain else None
        run.answer = draft.answer_text
        run.citations = build_citations(draft, labelled, as_of)
        run.retrieved = retrieved
        run.queries = [question]
        run.verification = verify_answer(draft, labelled, as_of)
        run.usage = budget.usage
        run.trace = [
            TraceStep(
                node="retrieve",
                detail=f"vector-only top {len(retrieved)} (no version/access filter)",
                duration_ms=round((t1 - t0) * 1000, 2),
            ),
            TraceStep(
                node="generate",
                detail=f"{len(draft.claims)} claim(s), no evidence gate or citation repair",
                duration_ms=round((t2 - t1) * 1000, 2),
                data={"generator": self.generator.label},
            ),
        ]
        return run
