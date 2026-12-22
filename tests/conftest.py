"""Shared fixtures. Every test uses its own runtime dir; nothing touches ./.runtime."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pytest

from policylens.config import Settings
from policylens.domain.models import AccessTag, Chunk, DocumentStatus, ScoredChunk
from policylens.services.container import Services, build_services
from policylens.services.seed import seed_corpus


def make_settings(runtime_dir: Path, **overrides: object) -> Settings:
    """Settings isolated from the developer's .env and POLICYLENS_* environment."""
    base: dict[str, object] = {
        "_env_file": None,
        "runtime_dir": runtime_dir,
        "llm_provider": "fixture",
        "embedding_provider": "hashing",
        "reranker": "lexical",
        "anthropic_api_key": None,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path / "runtime")


@pytest.fixture
def services(settings: Settings) -> Iterator[Services]:
    svc = build_services(settings)
    yield svc
    svc.close()


@pytest.fixture(scope="session")
def seeded(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Services]:
    """One seeded index shared by read-only tests (seeding takes ~1 s)."""
    settings = make_settings(tmp_path_factory.mktemp("seeded") / "runtime")
    svc = build_services(settings)
    seed_corpus(settings, svc.index)
    yield svc
    svc.close()


def make_chunk(
    chunk_id: str = "LV-100@v2#annual-leave-entitlement:0",
    text: str = "Employees receive 20 working days of paid vacation per calendar year.",
    *,
    effective_from: date = date(2025, 1, 1),
    effective_to: date | None = None,
    access: AccessTag = AccessTag.ALL,
    status: DocumentStatus = DocumentStatus.PUBLISHED,
    suspicious: bool = False,
    title: str = "Vacation and Annual Leave Policy",
) -> Chunk:
    doc_version_id, rest = chunk_id.split("#", 1)
    policy_id, version = doc_version_id.split("@")
    section = rest.split(":", 1)[0]
    return Chunk(
        chunk_id=chunk_id,
        doc_version_id=doc_version_id,
        policy_id=policy_id,
        version=version,
        title=title,
        family="leave",
        section_key=f"{doc_version_id}#{section}",
        section_heading=section.replace("-", " ").capitalize(),
        section_ordinal=3,
        paragraph_start=1,
        paragraph_end=1,
        page=None,
        text=text,
        content_hash="x",
        access=access,
        status=status,
        effective_from=effective_from,
        effective_to=effective_to,
        suspicious=suspicious,
    )


def scored(chunk: Chunk, rank: int = 1) -> ScoredChunk:
    return ScoredChunk(chunk=chunk, rank=rank, score=1.0 / rank, fused_score=1.0 / rank)


MD_DOC = """---
policy_id: TS-900
version: v1
title: Test Policy
family: testing
effective_from: 2025-01-01
status: published
access: all
format: md
owner: QA
---

Intro text before the first heading is ignored.

## 1. First section

Alpha paragraph one with 12 apples.

Alpha paragraph two.

## 2. Second section

Beta paragraph about bananas.
"""
