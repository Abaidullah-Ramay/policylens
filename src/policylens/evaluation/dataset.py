"""QA dataset schema and loading.

Ground truth references *section keys* (``LV-100@v2#annual-leave-entitlement``), which are fixed
by document headings before chunking. A retrieved chunk is relevant when its section key is in
``expected_sections``; this keeps labels valid if chunk sizes change.
"""

from __future__ import annotations

import hashlib
import re
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from policylens.domain.models import Role

Split = Literal["dev", "holdout"]


class QAExample(BaseModel):
    # d = dev, h = holdout (qa_v1); r = dev-only red-team supplement (qa_redteam_v1)
    id: str = Field(pattern=r"^[dhr]\d{2}$")
    split: Split
    category: str
    question: str
    role: Role = Role.EMPLOYEE
    as_of: date | None = None
    expected_sections: list[str] = Field(default_factory=list)
    required_facts: list[str] = Field(default_factory=list)
    expect_abstain: bool = False
    forbidden_doc_versions: list[str] = Field(default_factory=list)
    forbidden_facts: list[str] = Field(default_factory=list)
    notes: str = ""
    provenance: str = ""

    @field_validator("required_facts", "forbidden_facts")
    @classmethod
    def _valid_regex(cls, patterns: list[str]) -> list[str]:
        for p in patterns:
            re.compile(p)
        return patterns

    @property
    def answerable(self) -> bool:
        return not self.expect_abstain


def load_dataset(path: Path) -> list[QAExample]:
    examples = [
        QAExample.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ids = [e.id for e in examples]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate example ids in QA dataset")
    for e in examples:
        if e.answerable and (not e.expected_sections or not e.required_facts):
            raise ValueError(f"{e.id}: answerable examples need sections and facts")
    return examples


def dataset_version(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]
