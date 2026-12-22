"""Text normalisation shared by BM25, the hashing embedder, the gate and the verifier.

One tokenizer everywhere means "a query term is covered by the evidence" has the same meaning
for retrieval, for the sufficiency gate and for claim verification.
"""

from __future__ import annotations

import re
import unicodedata

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)?")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_POSSESSIVE_RE = re.compile(r"['’]s\b")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def _words(text: str) -> frozenset[str]:
    """Whitespace-separated word list -> set (word lists read better as prose)."""
    return frozenset(text.split())


STOPWORDS: frozenset[str] = _words(
    """a about above after again against all am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for from
    further had has have having he her here hers him his how i if in into is it its itself just
    me more most my no nor not now of off on once only or other our ours out over own same she
    should so some such than that the their theirs them then there these they this those through
    to too under until up very was we were what when where which while who whom why will with
    would you your yours get got may might must shall also per much many"""
)

# Words that carry no topical signal in this domain's questions. Two kinds:
# * framing words ("what is the policy on ...", "can I use ...");
# * interrogative/quantity words that ask *for* a value rather than *about* a topic
#   ("how often", "minimum", "limit") — the evidence states the value, not the question word.
# Kept deliberately short and generic; it was reviewed against the development split only.
GENERIC_QUERY_WORDS: frozenset[str] = _words(
    """policy policies corvella company rule rules allowed allow need needs tell know please
    current currently say says said question answer employee employees use using look looking
    want like able happen happens someone something thing things way really exactly still
    often early soon quickly fast long far minimum maximum limit limits much amount"""
)


def normalize(text: str) -> str:
    """Unicode-normalise, lower-case and strip control characters."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C" or ch in "\n\t ")
    # Possessives: "doctor's" -> "doctor" (otherwise a stray "s" token becomes a query term).
    return _POSSESSIVE_RE.sub("", text.lower())


def _stem(token: str) -> str:
    """Tiny, auditable suffix stripper ('requested'/'requesting' -> 'request', 'days' -> 'day').

    Rules: strip one of -ies/-ing/-ed/-es/-s (keeping a stem of >= 3 letters, never -ss), then
    drop a trailing 'e' so 'replace'/'replaced'/'replacing' agree. Stems need not be words; they
    only need to be consistent between questions and documents. A full stemmer would be harder
    to audit for a fixed synthetic corpus.
    """
    if token.isdigit() or len(token) <= 3 or token.endswith("ss"):
        return token
    stem = token
    if token.endswith("ies") and len(token) > 5:
        stem = token[:-3] + "y"
    else:
        for suffix in ("ing", "ed", "es", "s"):
            if token.endswith(suffix) and len(token) - len(suffix) >= 3:
                stem = token[: -len(suffix)]
                break
    if stem.endswith("e") and len(stem) > 3:
        stem = stem[:-1]
    return stem


_GENERIC_STEMS: frozenset[str] = frozenset(_stem(w) for w in GENERIC_QUERY_WORDS)


def tokenize(text: str) -> list[str]:
    """Lower-cased, stemmed tokens with stopwords removed."""
    return [_stem(t) for t in _TOKEN_RE.findall(normalize(text)) if t not in STOPWORDS]


def salient_terms(text: str) -> list[str]:
    """Query terms that must be supported by evidence (no stopwords/generic words, no dupes)."""
    seen: dict[str, None] = {}
    for tok in tokenize(text):
        if tok not in _GENERIC_STEMS and tok not in seen:
            seen[tok] = None
    return list(seen)


def numbers_in(text: str) -> set[str]:
    """Numeric facts in a text, normalised (e.g. '1,000' -> '1000')."""
    return {n.replace(",", "") for n in _NUMBER_RE.findall(text)}


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(text.strip()) if s.strip()]


def slugify(heading: str) -> str:
    """'3. Annual leave entitlement' -> 'annual-leave-entitlement'."""
    heading = re.sub(r"^\s*\d+[.)]\s*", "", heading)
    slug = re.sub(r"[^a-z0-9]+", "-", normalize(heading)).strip("-")
    return slug or "section"
