"""Evaluation dashboard: saved runs only — the UI never fabricates or recomputes metrics."""

from __future__ import annotations

from typing import Any

import streamlit as st

from policylens.ui.client import ApiError
from policylens.ui.components import get_client, mode_banner, show_api_error

METRICS = [
    ("recall_at_5", "Recall@5", True),
    ("mrr_at_10", "MRR@10", True),
    ("answer_accuracy", "Answer accuracy (rubric)", True),
    ("current_citation_precision", "Citations to version in force", True),
    ("section_citation_precision", "Citations to expected section", True),
    ("grounding_rate", "Claims passing checks", True),
    ("abstention_rate", "Abstained when it should", True),
    ("false_abstention_rate", "Abstained when answerable", False),
]


def _fmt(m: dict[str, Any]) -> str:
    if m["value"] is None:
        return "n/a"
    return f"{m['value']:.3f}  ({m['numerator']:g}/{m['denominator']})"


def render() -> None:
    st.title("Evaluation")
    if mode_banner() is None:
        return
    client = get_client()
    try:
        runs = client.eval_runs()
    except ApiError as exc:
        show_api_error(exc)
        return
    if not runs:
        st.info(
            "No evaluation runs yet. Run `uv run policylens eval --split holdout` "
            "(and `--split dev`), then reload.",
            icon=":material/query_stats:",
        )
        return
    label = {r["eval_id"]: f"{r['created_at']} · {r['split']} · {r['mode']}" for r in runs}
    eval_id = st.selectbox("Evaluation run", list(label), format_func=label.__getitem__)
    try:
        report = client.eval_run(eval_id)
    except ApiError as exc:
        show_api_error(exc)
        return

    ds = report["dataset"]
    st.caption(
        f"Dataset `{ds['path']}` v{ds['version']} · corpus v{ds['corpus_version']} · split "
        f"**{ds['split']}** · {ds['n_examples']} examples · scenario date {ds['scenario_date']}"
    )
    st.info(report["note"], icon=":material/info:")

    base, adv = report["metrics"]["baseline"], report["metrics"]["advanced"]
    st.dataframe(
        [
            {
                "metric": name,
                "baseline": _fmt(base[key]),
                "PolicyLens": _fmt(adv[key]),
                "higher is better": "yes" if higher else "no",
            }
            for key, name, higher in METRICS
        ]
        + [
            {
                "metric": "Citations to superseded versions (count)",
                "baseline": str(base["expired_citations"]),
                "PolicyLens": str(adv["expired_citations"]),
                "higher is better": "no",
            },
            {
                "metric": "Citations to forbidden versions (count)",
                "baseline": str(base["forbidden_citations"]),
                "PolicyLens": str(adv["forbidden_citations"]),
                "higher is better": "no",
            },
            {
                "metric": "Latency p50 / p95 (ms)",
                "baseline": f"{base['latency_ms']['p50']} / {base['latency_ms']['p95']}",
                "PolicyLens": f"{adv['latency_ms']['p50']} / {adv['latency_ms']['p95']}",
                "higher is better": "no",
            },
        ],
        hide_index=True,
        width="stretch",
    )

    st.subheader("By category")
    cats = sorted(report["by_category"]["advanced"])
    st.dataframe(
        [
            {
                "category": c,
                "n": report["by_category"]["advanced"][c]["n"],
                "baseline passed": report["by_category"]["baseline"][c]["passed"],
                "PolicyLens passed": report["by_category"]["advanced"][c]["passed"],
            }
            for c in cats
        ],
        hide_index=True,
        width="stretch",
    )

    st.subheader("Per-example results")
    pipeline = st.segmented_control(
        "Pipeline", ["advanced", "baseline"], default="advanced", format_func=str.capitalize
    )
    only_failures = st.toggle("Only failures", value=True)
    examples = report["examples"][pipeline or "advanced"]
    shown = [e for e in examples if e["failures"] or not only_failures]
    if not shown:
        st.success("No failures in this run for this pipeline.")
    st.dataframe(
        [
            {
                "id": e["id"],
                "category": e["category"],
                "question": e["question"],
                "status": e["status"],
                "failures": "; ".join(e["failures"]),
                "answer": e["answer"] or e["abstain_reason"],
                "citations": ", ".join(e["citations"]),
                "first relevant rank": e["first_relevant_rank"],
            }
            for e in shown
        ],
        hide_index=True,
        width="stretch",
    )
