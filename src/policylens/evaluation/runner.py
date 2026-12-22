"""Evaluation runner: baseline vs advanced on the same examples, saved as JSON.

Reports are written to ``.runtime/eval-runs/<eval_id>.json`` and indexed in SQLite so the API/UI
can show them. Live mode refuses to start without ``--confirm-live-spend`` and an example cap.
"""

from __future__ import annotations

import argparse
import json
import platform
import uuid
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from policylens.config import Settings
from policylens.errors import IndexNotReadyError
from policylens.evaluation.dataset import QAExample, dataset_version, load_dataset
from policylens.evaluation.metrics import ExampleScore, aggregate, by_category, score_example
from policylens.services.container import Services, build_services
from policylens.services.seed import corpus_version, seed_corpus

FIXTURE_NOTE = (
    "Fixture mode: answers come from a deterministic extractive simulator, not an LLM; embeddings "
    "from {embedder}. Retrieval, filtering, gating and citation checks are real; these numbers "
    "do not measure LLM answer quality."
)
LIVE_NOTE = (
    "Live mode: answers and rewrites come from the configured Claude model; scoring is the same "
    "deterministic rubric. Results depend on model version and date."
)
LIVE_EXAMPLE_CAP = 70


def run_evaluation(
    services: Services,
    examples: list[QAExample],
    split: str,
    dataset_path: Path | None = None,
) -> dict[str, Any]:
    settings = services.settings
    dataset_path = dataset_path or settings.qa_dataset_path
    scores: dict[str, list[ExampleScore]] = {"baseline": [], "advanced": []}
    for ex in examples:
        for pipeline in ("baseline", "advanced"):
            run = services.query.ask(
                ex.question,
                role=ex.role,
                as_of=ex.as_of,
                pipeline=pipeline,
                persist=False,
            )
            scores[pipeline].append(score_example(ex, run))
    created = datetime.now(UTC)
    eval_id = f"eval-{created.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    mode = settings.execution_mode
    return {
        "eval_id": eval_id,
        "created_at": created.isoformat(timespec="seconds"),
        "mode": mode,
        "note": LIVE_NOTE
        if mode == "live"
        else FIXTURE_NOTE.format(embedder=services.index.embedder.model_id),
        "dataset": {
            "path": dataset_path.name,
            "version": dataset_version(dataset_path),
            "corpus_version": corpus_version(settings.corpus_source_dir),
            "split": split,
            "n_examples": len(examples),
            "scenario_date": settings.scenario_date.isoformat(),
        },
        "config": {
            "baseline": services.query.config_snapshot("baseline"),
            "advanced": services.query.config_snapshot("advanced"),
        },
        "environment": {
            "python": platform.python_version(),
            "policylens": version("policylens"),
            "langgraph": version("langgraph"),
            "chromadb": version("chromadb"),
        },
        "metrics": {p: aggregate(s, mode) for p, s in scores.items()},
        "by_category": {p: by_category(s) for p, s in scores.items()},
        "examples": {p: [s.model_dump() for s in v] for p, v in scores.items()},
    }


def select_examples(examples: list[QAExample], split: str) -> list[QAExample]:
    return examples if split == "all" else [e for e in examples if e.split == split]


def run_cli(settings: Settings, args: argparse.Namespace) -> int:
    live = settings.execution_mode == "live"
    if live and not args.confirm_live_spend:
        print(
            "Refusing to run a live evaluation without --confirm-live-spend. Each example makes "
            "up to "
            f"{settings.max_llm_calls_per_run} Claude calls per pipeline (cost cap "
            f"${settings.max_cost_usd_per_run:.2f} per question)."
        )
        return 2
    dataset_path = (
        Path(args.dataset) if getattr(args, "dataset", None) else settings.qa_dataset_path
    )
    examples = select_examples(load_dataset(dataset_path), args.split)
    if getattr(args, "ids", None):
        wanted = [i.strip() for i in args.ids.split(",") if i.strip()]
        unknown = sorted(set(wanted) - {e.id for e in examples})
        if unknown:
            print(f"Unknown example ids for split {args.split}: {', '.join(unknown)}")
            return 2
        examples = [e for e in examples if e.id in wanted]
    cap = args.max_examples or (LIVE_EXAMPLE_CAP if live else None)
    if cap:
        examples = examples[:cap]
    services = build_services(settings)
    try:
        seeded = {r.doc_version_id for r in seed_corpus(settings, services.index)}
        extra = sorted({d.doc_version_id for d in services.repo.list_documents()} - seeded)
        if extra:
            # Uploaded documents change what is answerable, so scores would no longer be
            # comparable with the labelled dataset.
            raise IndexNotReadyError(
                f"index contains documents outside the evaluation corpus ({', '.join(extra)}); "
                "evaluate on a clean index: `policylens reset --yes && policylens seed`"
            )
        if not services.index.is_consistent():
            # Never report metrics from a silently degraded index (e.g. BM25-only retrieval).
            raise IndexNotReadyError(
                "vector index does not match the catalog; run `policylens sync`"
            )
        report = run_evaluation(services, examples, args.split, dataset_path)
        settings.eval_dir.mkdir(parents=True, exist_ok=True)
        path = settings.eval_dir / f"{report['eval_id']}.json"
        payload = json.dumps(report, indent=2, default=str)
        path.write_text(payload, encoding="utf-8")
        if args.out:
            Path(args.out).write_text(payload, encoding="utf-8")
        services.repo.save_eval_run(
            report["eval_id"], report["created_at"], args.split, report["mode"], report
        )
    finally:
        services.close()
    _print_summary(report, path)
    return 0


def _fmt(metric: dict[str, Any]) -> str:
    if metric["value"] is None:
        return "n/a"
    return f"{metric['value']:.3f} ({metric['numerator']}/{metric['denominator']})"


def _print_summary(report: dict[str, Any], path: Path) -> None:
    print(f"{report['eval_id']}  mode={report['mode']}  split={report['dataset']['split']}")
    keys = [
        "recall_at_5",
        "mrr_at_10",
        "answer_accuracy",
        "current_citation_precision",
        "section_citation_precision",
        "grounding_rate",
        "abstention_rate",
        "false_abstention_rate",
    ]
    print(f"{'metric':30} {'baseline':>22} {'advanced':>22}")
    for k in keys:
        b, a = report["metrics"]["baseline"][k], report["metrics"]["advanced"][k]
        print(f"{k:30} {_fmt(b):>22} {_fmt(a):>22}")
    for k in ("expired_citations", "forbidden_citations", "errors"):
        print(
            f"{k:30} {report['metrics']['baseline'][k]:>22} {report['metrics']['advanced'][k]:>22}"
        )
    failing = [e for e in report["examples"]["advanced"] if e["failures"]]
    print(f"advanced failures: {len(failing)}")
    for e in failing:
        print(f"  {e['id']} [{e['category']}] {'; '.join(e['failures'])}")
    print(f"report: {path}")
