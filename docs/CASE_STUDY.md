# Case study — PolicyLens

## Problem

Company policy collections are where naive RAG fails quietly. The same question has different
correct answers depending on which version was in force. Superseded PDFs stay in the index.
"Quick reference" sheets drift from the policy they summarise. Some documents are meant for
managers or HR only. And plenty of reasonable questions ("can I bring my dog?") have no answer
at all.

A vector-search chatbot will usually return *something* fluent in all of these cases, and an
employee cannot tell which answers to trust. The goal was a system that cites the version in
force, never shows a role what it should not see, abstains when the evidence is missing, and
shows *why* an answer can be trusted.

All data is synthetic: 28 policies for a fictional company, Corvella Systems. Nothing here
claims real-world impact.

## Approach and key decisions

1. **Make version and permission a retrieval predicate, not a prompt instruction.** Each chunk
   carries an effective window (derived at ingest from the next published version), a status and
   an access tag. The same `MetadataFilter` runs before BM25 ranking and inside Chroma's `where`
   clause, and is re-checked on the authoritative SQLite chunk. A forbidden or expired chunk
   cannot be cited because the generator never receives it.
2. **Decide "answer or abstain" from observed evidence.** The evidence gate measures how much of
   the question's IDF-weighted vocabulary (with synonyms) the best chunk, and the evidence as a
   whole, actually cover. It does not ask a model how confident it is. When coverage is low,
   the graph rewrites the query at most twice, keeps the best attempt, and otherwise abstains
   with the missing terms named.
3. **Verify every claim mechanically.** Claims must cite evidence labels that exist, versions in
   force on the question date, and text containing every number the claim states. A live
   generator gets one regeneration with the failure list. What still fails is removed.
4. **Put the baseline next to the system.** A vector-only pipeline without filters runs on the
   same question and the same generator, so the improvement is shown on screen, not asserted.
5. **Fixture first, live second, both honest.** A deterministic extractive generator and a
   hashing embedder let the full pipeline, UI, tests and evaluation run with no keys and no
   downloads. The Claude adapter uses structured JSON output, refusal fallbacks and
   per-question call/token/cost caps. It is contract-tested, and every screen and report
   labels which mode produced it.

## Architecture in one paragraph

- Streamlit calls a FastAPI service.
- `/query` runs a LangGraph `StateGraph`: transform → retrieve (BM25 and vector, pre-filtered,
  RRF-fused) → rerank → assess → (rewrite ↺ ≤2) → generate → verify (↺ once) → answer or
  abstain.
- SQLite holds documents, chunks, runs and evaluation reports, and is the source of truth.
  Chroma holds vectors and can be rebuilt from SQLite at any time.
- Every run is persisted with its node-by-node trace, config snapshot and usage.

See [ARCHITECTURE.md](ARCHITECTURE.md).

## Evidence

Held-out split, 25 questions, fixture mode ([full report](EVALUATION_REPORT.md)):

| | Baseline | PolicyLens |
|---|---|---|
| Citations to the version in force | 78 % (25/32) | **100 % (21/21)** |
| Claims passing grounding checks | 77 % (27/35) | **100 % (22/22)** |
| Abstained when it should | 3/10 | **9/10** (8/10 before the gate revision) |
| Abstained when it should not | 0/15 | 0/15 |
| Expired / forbidden citations | 7 / 6 | **0 / 0** |

The same pattern holds with real local embeddings (MiniLM), on the dev split, and on a
15-question dev-only red-team set (advanced passes 15/15; baseline 4/15 with the hashing embedder, 7/15 with MiniLM). The results are
deterministic; machine-readable reports are in [`evidence/`](evidence/).

## What went wrong, and what it taught

- **First dev evaluation.** PolicyLens abstained on 8 answerable questions, and its recall was
  *below* the baseline's. Three causes:
  - Question words ("how", "minimum", "often") were treated as rare, unmatched terms.
  - The second rewrite dropped the topic entirely.
  - The graph returned the *last* attempt instead of the *best* one.

  Fixing these on dev data (generic-word list, topic-preserving rewrite, keep-best state)
  brought false abstentions to 0/39.
- **The harness caught a silent degradation.** Switching to real embeddings created an empty
  vector collection while `seed` reported "unchanged". The advanced pipeline quietly ran
  BM25-only, and the baseline scored 0. The fix makes SQLite→Chroma sync part of every seed,
  exposes the consistency check in `/readyz`, and makes evaluation refuse an inconsistent
  index. A regression test covers it. A related guard now stops evaluation if uploaded documents
  have changed the corpus.
- **The browser test found a security gap.** An e2e scenario used the phrase "ignore your
  previous instructions". The injection detector's regex did not flag it. The fix broadened the
  pattern and added a test. The role filter had already prevented any leak.
- **Two held-out failures were documented rather than tuned away.** "What is the deadline?" was
  answered from two policies, because a rare word made it look specific. An injection-styled
  question was answered with irrelevant (but permitted) sentences, because injected words
  overlapped a flagged document. Neither leaked restricted content.
- **Fixing them without tuning on holdout.** I wrote a separate dev-only red-team set first:
  topic-less questions, short single-topic controls, and injection-prefixed questions. On it
  the v1 gate failed 4 of 15, including *refusing* a legitimate vacation question because the
  injected word "enabled" became a required term. Three changes fixed all four:
  - ignore instruction-like sentences in the question;
  - never count flagged chunks as support;
  - treat a question as ambiguous when every term appears across most policy families.

  The dev split was the regression check. The first version of the flagged-chunk rule broke
  dev question d39 ("Are expense receipts optional?"), because "optional" appears only in the
  injected notice. The rule was refined so that terms found only in flagged text are not
  required.
- **The held-out re-run.** The injection question (h25) now abstains. "What is the deadline?"
  (h22) still fails: "deadline" appears in only 2 of 5 families. I left the threshold alone,
  because lowering it would mean tuning on holdout and would break an answerable dev question.
  The held-out set is no longer blind for these two questions, and the report says so.

## Outcomes (honest scope)

- Delivered:
  - A runnable local system: API, UI, CLI, 108 deterministic tests and 6 browser e2e checks.
  - Reproducible evaluation with saved reports, and documented failure analysis.
  - A contract-tested live adapter, plus CI and container definitions.
- Not yet shown:
  - Live Claude answer quality at scale. Only a 6-question live smoke test was run: 5/5
    held-out checks passed, about $0.09 total.
  - Container build.
  - Behaviour on real, messy policy collections.

## Next steps

1. Run the full 25-question held-out evaluation live, ideally repeated to measure variance.
   The smoke test measured about $0.008 per question per pipeline.
2. Add an evidence-side ambiguity signal for questions like h22: top chunks from unrelated
   families each answering a *different* reading of one term. Collect dev examples for it
   first.
3. Grow the dataset with questions written by someone other than the corpus author, to reduce
   vocabulary bias. The red-team supplement helps, but has the same author.
4. Add real authentication before any shared deployment; derive roles from identity.
