"""Command-line entry point: ``uv run policylens <command>``.

Commands: seed, ask, compare, eval, serve-api, reset, sync.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from datetime import date

from policylens.config import PROJECT_ROOT, Settings, get_settings
from policylens.domain.models import Role, RunResult
from policylens.errors import PolicyLensError


def _print_run(run: RunResult) -> None:
    print(f"[{run.pipeline} · {run.mode}] status={run.status} latency={run.latency_ms:.0f}ms")
    if run.status == "answered":
        print(f"  answer: {run.answer}")
        for c in run.citations:
            flag = "current" if c.is_current else "NOT CURRENT"
            print(f"  [{c.label}] {c.doc_version_id} {c.anchor} ({flag})")
    else:
        print(f"  abstained: {run.abstain_reason}")
    if run.rewrites:
        print(f"  rewrites: {run.rewrites} -> {run.queries}")


def _cmd_seed(settings: Settings, _: argparse.Namespace) -> int:
    from policylens.services.container import build_services
    from policylens.services.seed import corpus_version, seed_corpus

    services = build_services(settings)
    try:
        results = seed_corpus(settings, services.index)
        counts: dict[str, int] = {}
        for r in results:
            counts[r.status] = counts.get(r.status, 0) + 1
        print(
            f"Seeded {len(results)} documents from {settings.corpus_source_dir.name}/ "
            f"(corpus version {corpus_version(settings.corpus_source_dir)}): {counts}"
        )
        print(
            f"Index: {services.repo.count_chunks()} chunks in SQLite, "
            f"{services.index.vectors.count()} vectors ({services.index.embedder.model_id})"
        )
    finally:
        services.close()
    return 0


def _cmd_ask(settings: Settings, args: argparse.Namespace) -> int:
    from policylens.services.container import build_services

    services = build_services(settings)
    try:
        as_of = date.fromisoformat(args.as_of) if args.as_of else None
        role = Role(args.role)
        if args.command == "compare":
            for run in services.query.compare(args.question, role=role, as_of=as_of).values():
                _print_run(run)
        else:
            run = services.query.ask(args.question, role=role, as_of=as_of, pipeline=args.pipeline)
            if args.json:
                print(run.model_dump_json(indent=2))
            else:
                _print_run(run)
    finally:
        services.close()
    return 0


def _cmd_eval(settings: Settings, args: argparse.Namespace) -> int:
    from policylens.evaluation.runner import run_cli

    return run_cli(settings, args)


def _cmd_sync(settings: Settings, _: argparse.Namespace) -> int:
    from policylens.services.container import build_services

    services = build_services(settings)
    try:
        print(json.dumps(services.index.sync_vectors()))
    finally:
        services.close()
    return 0


def _cmd_reset(settings: Settings, args: argparse.Namespace) -> int:
    target = settings.runtime_dir.resolve()
    # Refuse to delete anything outside this project: protects against a mis-set env var.
    if PROJECT_ROOT.resolve() not in target.parents:
        print(f"refusing to delete {target}: not inside {PROJECT_ROOT}", file=sys.stderr)
        return 2
    if not args.yes:
        print(f"This deletes {target}. Re-run with --yes to confirm.")
        return 1
    shutil.rmtree(target, ignore_errors=True)
    print(f"Removed {target}")
    return 0


def _cmd_serve_api(settings: Settings, _: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "policylens.api.app:create_app",
        factory=True,
        host=settings.api_host,
        port=settings.api_port,
        log_level="info",
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="policylens", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("seed", help="ingest the synthetic corpus (idempotent)")
    for name in ("ask", "compare"):
        p = sub.add_parser(name, help=f"{name} a question from the terminal")
        p.add_argument("question")
        p.add_argument("--role", default="employee", choices=[r.value for r in Role])
        p.add_argument("--as-of", help="YYYY-MM-DD (defaults to the scenario date)")
        if name == "ask":
            p.add_argument("--pipeline", default="advanced", choices=["advanced", "baseline"])
            p.add_argument("--json", action="store_true", help="print the full run record")
    ev = sub.add_parser("eval", help="run the evaluation harness")
    ev.add_argument("--split", default="dev", choices=["dev", "holdout", "all"])
    ev.add_argument("--out", help="also write the report JSON to this path")
    ev.add_argument(
        "--dataset",
        help="QA JSONL file (default: data/fixtures/qa/qa_v1.jsonl); e.g. qa_redteam_v1.jsonl",
    )
    ev.add_argument("--max-examples", type=int, default=None)
    ev.add_argument("--ids", help="comma-separated example ids to run, e.g. h05,h22")
    ev.add_argument(
        "--confirm-live-spend",
        action="store_true",
        help="required when POLICYLENS_LLM_PROVIDER=anthropic (real API calls cost money)",
    )
    sub.add_parser("sync", help="repair the vector index from SQLite")
    rs = sub.add_parser("reset", help="delete local runtime state (.runtime/)")
    rs.add_argument("--yes", action="store_true")
    sub.add_parser("serve-api", help="run the FastAPI server")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    handlers = {
        "seed": _cmd_seed,
        "ask": _cmd_ask,
        "compare": _cmd_ask,
        "eval": _cmd_eval,
        "sync": _cmd_sync,
        "reset": _cmd_reset,
        "serve-api": _cmd_serve_api,
    }
    try:
        return handlers[args.command](get_settings(), args)
    except PolicyLensError as exc:
        print(f"error [{exc.code}]: {exc.message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
