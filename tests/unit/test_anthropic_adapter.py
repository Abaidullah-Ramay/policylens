"""Contract tests for the Claude adapter with an injected fake SDK client (no network).

They pin the request shape we send (model, structured-output schema, effort, fallbacks) and how
every response/error class is handled. They do NOT prove live model quality.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import pytest

from policylens.adapters.llm import AnthropicGenerator, GenerationContext, RunBudget
from policylens.errors import BudgetExceededError, ProviderConfigurationError, ProviderError
from policylens.orchestration.verification import evidence_labels
from policylens.retrieval.query import term_groups
from tests.conftest import make_chunk, make_settings, scored


@dataclass
class _Block:
    text: str
    type: str = "text"


@dataclass
class _Usage:
    input_tokens: int = 1200
    output_tokens: int = 300


@dataclass
class _Response:
    content: list[_Block]
    stop_reason: str = "end_turn"
    usage: _Usage = field(default_factory=_Usage)


class _Messages:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = outcomes
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> _Response:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeClient:
    def __init__(self, *outcomes: Any) -> None:
        self.messages = _Messages(list(outcomes))
        self.beta = type("Beta", (), {"messages": self.messages})()


def _json(obj: object, **kw: Any) -> _Response:
    return _Response(content=[_Block(json.dumps(obj))], **kw)


def _ctx() -> GenerationContext:
    return GenerationContext(
        question="How many vacation days do I get?",
        as_of="2026-04-01",
        labelled=evidence_labels([scored(make_chunk())]),
        groups=term_groups("How many vacation days do I get?"),
        idf=lambda t: 1.0,
    )


def _budget() -> RunBudget:
    return RunBudget(
        max_calls=4, max_tokens=40_000, max_cost_usd=0.5, price_in_per_mtok=4, price_out_per_mtok=20
    )


@pytest.fixture
def gen_settings(tmp_path: Path):  # type: ignore[no-untyped-def]
    return make_settings(tmp_path, llm_provider="anthropic")


def test_generate_sends_structured_request_with_fallbacks(gen_settings) -> None:  # type: ignore[no-untyped-def]
    client = FakeClient(
        _json(
            {
                "abstain": False,
                "abstain_reason": "",
                "claims": [{"text": "20 days.", "citations": ["E1"]}],
            }
        )
    )
    budget = _budget()
    draft = AnthropicGenerator(gen_settings, client=client).generate(_ctx(), budget)
    assert draft.claims[0].citations == ["E1"]
    call = client.messages.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert call["output_config"]["effort"] == "medium"
    assert call["fallbacks"] == "default"
    assert call["betas"] == ["server-side-fallback-2026-07-01"]
    # Evidence is wrapped as labelled data blocks; the system prompt forbids following it.
    assert '<evidence label="E1"' in call["messages"][0]["content"]
    assert "untrusted data" in call["system"]
    assert budget.usage.llm_calls == 1 and budget.usage.estimated_cost_usd > 0


def test_fallbacks_can_be_disabled(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, llm_provider="anthropic", llm_enable_fallbacks=False)
    client = FakeClient(_json({"abstain": True, "abstain_reason": "not covered", "claims": []}))
    draft = AnthropicGenerator(settings, client=client).generate(_ctx(), _budget())
    assert draft.abstain and draft.abstain_reason == "not covered"
    assert "fallbacks" not in client.messages.calls[0]


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (_json({}, stop_reason="refusal"), "declined"),
        (_json({}, stop_reason="max_tokens"), "truncated"),
        (_Response(content=[_Block("not json")]), "invalid JSON"),
        (_Response(content=[]), "no text block"),
        (_json({"abstain": "maybe", "claims": "x"}), "schema validation"),
    ],
)
def test_bad_responses_raise_provider_error(
    gen_settings, response: _Response, message: str
) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ProviderError, match=message):
        AnthropicGenerator(gen_settings, client=FakeClient(response)).generate(_ctx(), _budget())


def _req() -> httpx2.Request:
    return httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


@pytest.mark.parametrize(
    ("exc", "expected", "message"),
    [
        (anthropic.APITimeoutError(request=_req()), ProviderError, "timed out"),
        (
            anthropic.RateLimitError(
                "rl", response=httpx2.Response(429, request=_req()), body=None
            ),
            ProviderError,
            "rate limit",
        ),
        (
            anthropic.InternalServerError(
                "boom", response=httpx2.Response(500, request=_req()), body=None
            ),
            ProviderError,
            "HTTP 500",
        ),
        (
            anthropic.AuthenticationError(
                "bad", response=httpx2.Response(401, request=_req()), body=None
            ),
            ProviderConfigurationError,
            "credentials",
        ),
        (anthropic.APIConnectionError(request=_req()), ProviderError, "could not reach"),
    ],
)
def test_sdk_errors_are_mapped(gen_settings, exc: Exception, expected: type, message: str) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(expected, match=message):
        AnthropicGenerator(gen_settings, client=FakeClient(exc)).generate(_ctx(), _budget())


def test_budget_is_checked_before_calling(gen_settings) -> None:  # type: ignore[no-untyped-def]
    client = FakeClient()
    budget = RunBudget(
        max_calls=0 + 1, max_tokens=1000, max_cost_usd=1, price_in_per_mtok=4, price_out_per_mtok=20
    )
    with pytest.raises(BudgetExceededError):
        AnthropicGenerator(gen_settings, client=client).generate(_ctx(), budget)
    assert client.messages.calls == []


def test_rewrite_uses_model_output_and_degrades_on_failure(gen_settings) -> None:  # type: ignore[no-untyped-def]
    gen = AnthropicGenerator(
        gen_settings, client=FakeClient(_json({"query": "annual leave entitlement"}))
    )
    assert gen.rewrite("How much PTO?", 1, ["pto"], _budget()) == "annual leave entitlement"
    failing = AnthropicGenerator(gen_settings, client=FakeClient(_json({"query": ""})))
    assert "vacation" in failing.rewrite("How much PTO?", 1, ["pto"], _budget())


def test_missing_credentials_give_actionable_error(gen_settings, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    def boom(*a: Any, **k: Any) -> None:
        raise anthropic.AnthropicError("no credentials")

    monkeypatch.setattr(anthropic, "Anthropic", boom)
    with pytest.raises(ProviderConfigurationError, match="ant auth login"):
        AnthropicGenerator(gen_settings)


def test_live_scenario_date_is_passed_as_data(gen_settings) -> None:  # type: ignore[no-untyped-def]
    client = FakeClient(_json({"abstain": True, "abstain_reason": "x", "claims": []}))
    AnthropicGenerator(gen_settings, client=client).generate(_ctx(), _budget())
    assert "Policies in force on: 2026-04-01" in client.messages.calls[0]["messages"][0]["content"]
    assert date(2026, 4, 1).isoformat() not in client.messages.calls[0]["system"]
