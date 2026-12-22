"""Deterministic query transformation and rewriting.

Two jobs:

1. Expand employee vocabulary ("PTO", "WFH", "laptop") into policy vocabulary before retrieval.
2. Define *term groups* for the evidence gate: each salient question term plus the alternative
   phrasings that count as covering it. The gate scores evidence against these groups in both
   fixture and live mode, so abstention never depends on an LLM's self-assessment.

The thesaurus is small and hand-written for this fictional domain. It was written from the
corpus vocabulary and tuned only against the development split.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from policylens.domain.text import normalize, salient_terms, tokenize

# Abbreviations expanded in the initial transform (always applied).
ABBREVIATIONS: dict[str, str] = {
    "pto": "paid time off vacation",
    "wfh": "work from home remote",
    "mfa": "multi-factor authentication",
    "2fa": "multi-factor authentication",
    "coi": "conflicts of interest",
    "hr": "people operations",
    "ai": "generative ai",
    "genai": "generative ai",
}

# Synonyms added by rewrite attempt 1 and accepted by the gate as covering the head term.
# Keys and values are written in plain words; they are tokenised (stemmed) on load.
THESAURUS: dict[str, tuple[str, ...]] = {
    "vacation": ("annual leave", "paid time off"),
    "holiday": ("vacation", "floating holiday"),
    "time off": ("vacation", "leave"),
    "days off": ("vacation",),
    "sick": ("illness", "unwell"),
    "doctor": ("medical certificate",),
    "note": ("certificate",),
    "maternity": ("parental leave", "primary caregiver"),
    "paternity": ("parental leave", "secondary caregiver"),
    "baby": ("birth", "parental leave"),
    "adopt": ("adoption",),
    "remote": ("hybrid", "home"),
    "home": ("remote",),
    "office": ("hybrid", "anchor days"),
    "laptop": ("equipment", "device"),
    "computer": ("laptop", "equipment"),
    "monitor": ("equipment",),
    "broken": ("lost", "stolen"),
    "abroad": ("another country",),
    "overseas": ("another country", "abroad"),
    "expense": ("reimburse", "reimbursed"),
    "reimbursement": ("reimbursed", "expense"),
    "claim": ("expense report",),
    "food": ("meal", "per diem"),
    "meal": ("per diem",),
    "dinner": ("meal", "per diem"),
    "flight": ("air travel", "economy"),
    "fly": ("flight", "air travel"),
    "plane": ("flight",),
    "hotel": ("hotels",),
    "card": ("corporate card",),
    "password": ("passphrase",),
    "login": ("authentication", "password"),
    "phishing": ("phish", "suspicious email"),
    "hack": ("security incident",),
    "breach": ("security incident",),
    "chatgpt": ("generative ai",),
    "chatbot": ("generative ai",),
    "gift": ("gifts", "hospitality"),
    "present": ("gift",),
    "whistleblower": ("speak up", "clearline"),
    "anonymous": ("anonymously",),
    "report": ("reporting",),
    "fired": ("employment ends", "termination"),
    "quit": ("employment ends", "termination"),
    "leave the company": ("employment ends",),
    "side job": ("outside employment",),
    "second job": ("outside employment",),
    "rollover": ("carry over", "carryover"),
    "roll over": ("carry over",),
    "unused": ("carry over", "carryover"),
    "replace": ("refresh", "replacement"),
    "eligible": ("eligibility",),
    "change": ("rotation", "expire"),
    "book": ("booking",),
    "child": ("family member",),
    "kid": ("child", "family member"),
    "misconduct": ("concern",),
}


@dataclass(frozen=True, slots=True)
class TermGroup:
    """A salient question term and the token sequences that count as covering it."""

    term: str
    alternatives: tuple[tuple[str, ...], ...]


def _phrase_tokens(phrase: str) -> tuple[str, ...]:
    return tuple(tokenize(phrase))


def _thesaurus_hits(text: str) -> list[tuple[str, tuple[str, ...]]]:
    norm = f" {normalize(text)} "
    stems = set(tokenize(text))
    hits: list[tuple[str, tuple[str, ...]]] = []
    for key, synonyms in THESAURUS.items():
        key_tokens = _phrase_tokens(key)
        if (" " in key and f" {key} " in norm) or (len(key_tokens) == 1 and key_tokens[0] in stems):
            hits.append((key, synonyms))
    return hits


def transform_query(question: str) -> str:
    """Initial transform: normalise whitespace and expand known abbreviations."""
    words = normalize(question).split()
    extra = [ABBREVIATIONS[w.strip("?.,!")] for w in words if w.strip("?.,!") in ABBREVIATIONS]
    base = " ".join(question.split())
    return f"{base} {' '.join(extra)}".strip() if extra else base


def term_groups(question: str) -> list[TermGroup]:
    """Salient terms of the *original* question with their accepted alternatives."""
    synonyms_by_stem: dict[str, list[tuple[str, ...]]] = {}
    for key, syns in _thesaurus_hits(question):
        key_tokens = _phrase_tokens(key)
        for stem in key_tokens:
            synonyms_by_stem.setdefault(stem, []).extend(_phrase_tokens(s) for s in syns)
    for abbr, expansion in ABBREVIATIONS.items():
        if abbr in normalize(question).replace("?", " ").split():
            synonyms_by_stem.setdefault(abbr, []).append(_phrase_tokens(expansion))
            for token in _phrase_tokens(expansion):
                synonyms_by_stem.setdefault(abbr, []).append((token,))
    groups: list[TermGroup] = []
    for term in salient_terms(question):
        alts = [(term,), *synonyms_by_stem.get(term, [])]
        groups.append(TermGroup(term=term, alternatives=tuple(a for a in alts if a)))
    return groups


def rewrite_query(question: str, attempt: int, missing_terms: list[str]) -> str:
    """Deterministic rewrite used in fixture mode (and as the live-mode fallback).

    * attempt 1 — synonym expansion: append thesaurus alternatives for every matched term.
    * attempt 2 — keywords: drop the question's framing words, keep its salient terms and repeat
      the still-missing ones so BM25 weights them more, while keeping the topic in the query.
    """
    if attempt <= 1:
        expansions = [s for _, syns in _thesaurus_hits(question) for s in syns]
        return f"{transform_query(question)} {' '.join(expansions)}".strip()
    terms = [w for w in re.findall(r"[A-Za-z0-9-]+", question) if salient_terms(w)]
    missing = set(missing_terms)
    emphasis = [w for w in terms if salient_terms(w)[0] in missing]
    expansions = [s for _, syns in _thesaurus_hits(" ".join(emphasis)) for s in syns]
    return " ".join([*terms, *emphasis, *expansions]).strip()
