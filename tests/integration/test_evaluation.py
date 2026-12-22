"""Evaluation harness and dataset integrity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from policylens.config import get_settings
from policylens.errors import IndexNotReadyError
from policylens.evaluation.dataset import load_dataset
from policylens.evaluation.metrics import aggregate
from policylens.evaluation.runner import run_cli, run_evaluation, select_examples
from policylens.ingestion.parser import parse_markdown
from policylens.services.container import Services, build_services
from policylens.services.seed import seed_corpus
from tests.conftest import make_settings

pytestmark = pytest.mark.integration


def test_dataset_split_and_labels_match_spec(seeded: Services) -> None:
    examples = load_dataset(seeded.settings.qa_dataset_path)
    dev = [e for e in examples if e.split == "dev"]
    holdout = [e for e in examples if e.split == "holdout"]
    assert (len(examples), len(dev), len(holdout)) == (70, 45, 25)
    assert sum(e.expect_abstain for e in holdout) == 10
    # Every labelled section exists in the seeded corpus (labels written before chunking).
    sections = {c.section_key for c in seeded.index.all_chunks()}
    for e in examples:
        for key in e.expected_sections:
            assert key in sections, (e.id, key)


def test_redteam_supplement_is_dev_only_and_labelled(seeded: Services) -> None:
    path = seeded.settings.qa_dataset_path.with_name("qa_redteam_v1.jsonl")
    examples = load_dataset(path)
    assert examples and all(e.split == "dev" and e.id.startswith("r") for e in examples)
    sections = {c.section_key for c in seeded.index.all_chunks()}
    for e in examples:
        for key in e.expected_sections:
            assert key in sections, (e.id, key)


def test_report_contains_required_fields(seeded: Services) -> None:
    examples = select_examples(load_dataset(seeded.settings.qa_dataset_path), "holdout")[:6]
    report = run_evaluation(seeded, examples, "holdout")
    assert report["mode"] == "fixture" and "do not measure" in report["note"]
    assert report["dataset"]["n_examples"] == 6 and report["dataset"]["split"] == "holdout"
    assert report["dataset"]["version"] and report["dataset"]["corpus_version"]
    for pipeline in ("baseline", "advanced"):
        m = report["metrics"][pipeline]
        assert {"value", "numerator", "denominator"} <= set(m["recall_at_5"])
        assert m["usage"]["estimated_cost_usd"] is None  # unknown in fixture mode, not 0
        assert len(report["examples"][pipeline]) == 6
    json.dumps(report, default=str)


def test_empty_denominators_are_none_not_zero() -> None:
    m = aggregate([], "fixture")
    assert m["recall_at_5"]["value"] is None and m["latency_ms"]["p50"] is None


def test_live_eval_requires_explicit_spend_confirmation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = make_settings(tmp_path / "rt", llm_provider="anthropic")
    args = argparse.Namespace(split="dev", out=None, max_examples=None, confirm_live_spend=False)
    assert run_cli(settings, args) == 2
    assert "--confirm-live-spend" in capsys.readouterr().out


def test_default_settings_are_fixture_and_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("POLICYLENS_LLM_PROVIDER", "POLICYLENS_API_HOST"):
        monkeypatch.delenv(var, raising=False)
    s = get_settings(_env_file=None)
    assert s.execution_mode == "fixture" and s.api_host == "127.0.0.1"
    assert (s.api_port, s.ui_port) == (8102, 8502)


def test_eval_refuses_index_with_uploaded_documents(tmp_path: Path) -> None:
    settings = make_settings(tmp_path / "rt")
    services = build_services(settings)
    try:
        seed_corpus(settings, services.index)
        pet = Path(__file__).parent.parent / "fixtures" / "pet_policy.md"
        services.index.ingest(parse_markdown(pet.read_text(), "pet_policy.md"))
    finally:
        services.close()
    args = argparse.Namespace(split="dev", out=None, max_examples=2, confirm_live_spend=False)
    with pytest.raises(IndexNotReadyError, match="RW-399@v1"):
        run_cli(settings, args)


def test_eval_ids_select_examples_and_reject_unknown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = make_settings(tmp_path / "rt")
    args = argparse.Namespace(
        split="holdout", out=None, max_examples=None, confirm_live_spend=False, ids="h99"
    )
    assert run_cli(settings, args) == 2
    assert "h99" in capsys.readouterr().out
    out = tmp_path / "r.json"
    args = argparse.Namespace(
        split="holdout", out=str(out), max_examples=None, confirm_live_spend=False, ids="h05,h22"
    )
    assert run_cli(settings, args) == 0
    report = json.loads(out.read_text())
    assert [e["id"] for e in report["examples"]["advanced"]] == ["h05", "h22"]
