from policylens.domain.text import (
    numbers_in,
    salient_terms,
    slugify,
    split_sentences,
    tokenize,
)
from policylens.retrieval.query import rewrite_query, term_groups, transform_query


def test_stemming_is_consistent_between_inflections() -> None:
    assert tokenize("requested requesting request requests") == ["request"] * 4
    assert tokenize("replace replaced replacing") == ["replac"] * 3
    assert tokenize("days") == tokenize("day")


def test_possessive_does_not_create_stray_token() -> None:
    assert tokenize("doctor's note") == tokenize("doctor note")


def test_stopwords_and_generic_words_are_not_salient() -> None:
    assert salient_terms("How often do I have to change my password?") == ["chang", "password"]
    assert salient_terms("What is the limit?") == []


def test_numbers_are_normalised() -> None:
    assert numbers_in("USD 1,000 within 30 days, 2.5 hours") == {"1000", "30", "2.5"}


def test_slugify_strips_numbering() -> None:
    assert slugify("3. Annual leave entitlement") == "annual-leave-entitlement"
    assert slugify("!!!") == "section"


def test_sentence_split() -> None:
    assert split_sentences("One. Two 2. Three!") == ["One.", "Two 2.", "Three!"]


def test_transform_expands_abbreviations() -> None:
    assert "paid time off vacation" in transform_query("How much PTO do I get?")
    assert transform_query("  plain   question ") == "plain question"


def test_term_groups_accept_thesaurus_alternatives() -> None:
    groups = {g.term: g for g in term_groups("How often are laptops replaced?")}
    assert ("refresh",) in groups["replac"].alternatives
    assert ("equipment",) in groups["laptop"].alternatives


def test_rewrites_are_deterministic_and_keep_topic() -> None:
    q = "Can I bring my dog to the office?"
    first = rewrite_query(q, 1, ["dog"])
    assert first == rewrite_query(q, 1, ["dog"])
    assert "hybrid" in first  # office -> hybrid/anchor days expansion
    second = rewrite_query(q, 2, ["dog"])
    assert "dog" in second and "office" in second
