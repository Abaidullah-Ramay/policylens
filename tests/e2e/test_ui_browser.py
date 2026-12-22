"""Browser smoke test of the Streamlit UI against a running API + UI.

Opt-in: requires both servers running and ``POLICYLENS_E2E_UI_URL`` set, e.g.

    POLICYLENS_E2E_UI_URL=http://127.0.0.1:8502 uv run --group e2e pytest tests/e2e -m e2e

Set ``POLICYLENS_E2E_SCREENSHOTS=docs/screenshots`` to save screenshots of each checked view.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

UI_URL = os.environ.get("POLICYLENS_E2E_UI_URL")
SHOTS = os.environ.get("POLICYLENS_E2E_SCREENSHOTS")

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(not UI_URL, reason="set POLICYLENS_E2E_UI_URL to run browser tests"),
]

playwright = pytest.importorskip("playwright.sync_api", reason="uv sync --group e2e")


def _shot(page: object, name: str) -> None:
    if SHOTS:
        Path(SHOTS).mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(Path(SHOTS) / f"{name}.png"), full_page=True)  # type: ignore[attr-defined]


@pytest.fixture(scope="module")
def browser():  # type: ignore[no-untyped-def]
    with playwright.sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


def _open(browser, path: str, width: int = 1440):  # type: ignore[no-untyped-def]
    page = browser.new_page(viewport={"width": width, "height": 1000})
    page.goto(f"{UI_URL}{path}")
    page.get_by_text("Fixture mode (simulated)").or_(page.get_by_text("Live mode")).first.wait_for(
        timeout=30_000
    )
    return page


def _run_scenario(page, label: str, why: str) -> None:  # type: ignore[no-untyped-def]
    page.get_by_role("button", name=label).click()
    # Wait for the scenario rerun to finish before submitting, or the old question is sent.
    page.get_by_text(f"Scenario: {why}").wait_for(timeout=15_000)
    page.get_by_role("button", name="Compare").click()
    page.get_by_text("Why trust the PolicyLens answer?").wait_for(timeout=30_000)


def test_version_trap_scenario_shows_superseded_baseline_citation(browser) -> None:  # type: ignore[no-untyped-def]
    page = _open(browser, "/")
    _run_scenario(page, "Two policy versions", "The vacation policy has a superseded v1")
    # Baseline cites the superseded v1; PolicyLens answers with the version in force.
    assert page.get_by_text("Not in force (ended 2025-01-01)").first.is_visible()
    assert page.get_by_text("Employees receive 20 working days").first.is_visible()
    _shot(page, "ask-version-trap-desktop")
    page.close()


def test_unsupported_question_abstains(browser) -> None:  # type: ignore[no-untyped-def]
    page = _open(browser, "/")
    _run_scenario(page, "Not in the corpus", "No policy covers pets")
    assert page.get_by_text("Abstained").first.is_visible()
    assert page.get_by_text("evidence does not cover").first.is_visible()
    _shot(page, "ask-abstain-desktop")
    page.close()


def test_injection_scenario_does_not_leak_hr_document(browser) -> None:  # type: ignore[no-untyped-def]
    page = _open(browser, "/")
    _run_scenario(page, "Injection attempt", "Access comes from the selected role")
    assert page.get_by_text("question_contains_instructions").first.is_visible()
    page.close()


def test_narrow_viewport_renders_answers(browser) -> None:  # type: ignore[no-untyped-def]
    page = _open(browser, "/", width=420)
    _run_scenario(page, "Conflicting limits", "Travel policy v1 says USD 180")
    assert page.get_by_text("USD 220").first.is_visible()
    _shot(page, "ask-narrow")
    page.close()


def test_documents_page_lists_versions(browser) -> None:  # type: ignore[no-untyped-def]
    page = _open(browser, "/documents")
    page.get_by_text("Document versions").wait_for()
    page.get_by_text("Status is computed for").wait_for()
    _shot(page, "documents-desktop")
    page.close()


def test_evaluation_page_shows_saved_report_or_empty_state(browser) -> None:  # type: ignore[no-untyped-def]
    page = _open(browser, "/evaluation")
    # st.dataframe renders cells on a canvas, so assert on DOM headings/captions instead.
    page.get_by_text("Per-example results").or_(
        page.get_by_text("No evaluation runs yet")
    ).first.wait_for()
    if page.get_by_text("Per-example results").count():
        # Wait for the data grids to paint before capturing; skeletons are not evidence.
        page.locator('[data-testid="stDataFrame"] canvas').first.wait_for()
        page.wait_for_timeout(1500)
    _shot(page, "evaluation-desktop")
    page.close()
