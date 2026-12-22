# Build status — PolicyLens

Living build log, updated at every milestone. All dates are the build session date (2026-12-22).

## Plan (milestones)

- [x] M1 Scope & design: guides read, stack verified, ADRs, threat list, route/graph contracts.
- [x] M2 Foundations: uv project, lockfile, config, `.env.example`, lint/type/test config, domain models, synthetic corpus + QA set, data tests.
- [x] M3 Vertical slice: seed → ingest → hybrid retrieval → gate → fixture answer → citation check → API → Streamlit, with one success and one abstention.
- [x] M4 Core features: baseline vs advanced compare, bounded rewrite loop (LangGraph), version/access filtering, upload, run traces, Claude adapter with budgets/guardrails, polished UI.
- [x] M5 Evaluation & red-team: dev/holdout scorers, metrics JSON, injection/version/duplicate tests, report.
- [x] M6 Delivery: lint/format/type/tests/smoke/eval, CI, README, case study, deployment notes, final review, clean-copy check.
  - Container image **not built** (no Docker daemon available).
  - Live Claude smoke **done** (iteration 3): 6 questions, about $0.09. Full live holdout not yet run.

## Decisions

The ADR table is in [ARCHITECTURE.md](ARCHITECTURE.md#decisions-adrs). In summary:

1. LangGraph `StateGraph` for the bounded advanced pipeline.
2. An in-house BM25, so the same metadata predicate applies to both retrievers.
3. SQLite as the source of truth, with Chroma as a derived index.
4. A hashing embedder as the fixture default; MiniLM optional.
5. Pre-filtering instead of post-filtering.
6. Claude `claude-opus-5-5` with structured output, effort `medium`, server-side refusal fallback, and per-run caps (4 calls / 40k tokens / $0.50).
7. An extractive fixture generator that goes through the same verifier as live output.
8. Keep-best state across rewrites.
9. Holdout run once with the configuration frozen.
10. Simulated roles.

Versions were verified against the installed packages: Python 3.12, uv 0.13.5, FastAPI 0.168, LangGraph 1.3.5, chromadb 1.5.9, Streamlit 1.69, anthropic 2.24, pypdf 7.4, fpdf2 2.9.

## Risks and how they are handled

| Risk | Handling | Status |
|---|---|---|
| Fixture metrics mistaken for LLM quality | Mode banner on every UI page, a `note` field in every eval report, wording in README and report | Done |
| Injected instructions in documents | Flag at ingest, reranker penalty, fixture never quotes flagged chunks, evidence passed as data, permissions in code | Done; residual h25 gate weakness documented |
| Stale vectors after embedder switch | `sync_vectors` on seed, `/readyz` consistency check, eval refuses | Fixed after it was found (see log) |
| Uploads contaminating eval | Eval refuses documents outside the seed corpus | Fixed after it was found (see log) |
| Live spend | Per-run caps, `--confirm-live-spend`, live example cap, CI fixture-only | Done; live spend so far is about $0.09, approved by the user (budget: their $4.70 credit) |

## Progress log

### M1–M2: design and foundations
- Read the parent and project CLAUDE.md, all docs/, and both rule files.
- Chose the stack; uv project with `uv.lock`; strict mypy; ruff; pytest markers (`integration`, `live`, `local_models`, `e2e`).
- Wrote the corpus: 28 documents, 5 families, 6 rendered to PDF. 131 chunks, corpus version `f9c5a6c89325`.
- Wrote 70 QA examples (45 dev / 25 holdout, of which 10 are holdout abstentions), dataset version `e0bbf33fc7a0`.

### M3: vertical slice
- CLI seed: 28 added, 131 chunks / 131 vectors. Reseed reports all `unchanged` (idempotent).
- `compare` on the dog question: advanced abstains after 2 rewrites; baseline cites the expired RW-300 v1.

### M4: core features
- API with error envelope, probes, upload limits and concurrency cap.
- Streamlit Ask / Documents / Evaluation pages with scenarios, trust panel, trace and retrieval tabs.
- Claude adapter with fake-client contract tests.
- Fixes found along the way:
  - FastAPI could not resolve a locally scoped `Annotated` dependency alias, so it was moved to module level.
  - Framework 404/405 responses now use the error envelope.
  - The sanitizer turned tabs into nothing, gluing words together; control characters now become spaces.

### M5: evaluation and red-team
- **First dev run:** 8 false abstentions; recall below baseline. Root causes:
  - generic question words counted as rare terms;
  - the 2nd rewrite dropped the topic;
  - the last attempt was returned instead of the best;
  - weak stemming;
  - possessive "'s" became a token.

  All fixed on dev. False abstention is now 0/39.
- Holdout run once with the configuration frozen. Two failures (h22 ambiguous, h25 injection-styled) were documented, not tuned.
- **Bug found by eval:** switching to the MiniLM embedder left an empty Chroma collection, and the eval silently ran BM25-only. Fixed with `sync_vectors` on seed, `is_consistent()`, and an eval refusal; regression test `test_switching_embedder_reembeds_on_seed`. The invalid reports were discarded.
- Cross-encoder reranker tried on dev: MRR 0.974, same two failures. Not adopted as default.

### M6: delivery (verification evidence)
- **Quality gate:**
  - `ruff check` passes; `ruff format --check` passes (64 files).
  - `mypy` strict: no issues in 48 source files.
  - `pytest`: **102 passed** (64 unit + 38 integration); the e2e module skips unless `POLICYLENS_E2E_UI_URL` is set.
  - pytest `addopts` was changed from `-q --strict-markers` to `--strict-markers`. The doubled `-q` had suppressed the pass/fail summary line.
- **Browser e2e (Playwright Chromium, against the running servers on 127.0.0.1:8102 / 8502):** 6 passed. Screenshots saved to `docs/screenshots/`.
- **API smoke with curl against the running API:**
  - `/healthz` and `/readyz` return 200.
  - `/query` answered with LV-100@v2 citations.
  - The dog question abstained (`evidence does not cover: bring, dog`).
  - `as_of=2024-06-01` cited LV-100@v1.
  - A bad role and a 2-character question gave `422 invalid_input` with field details.
  - A non-UUID run id gave 422.
  - A binary upload gave `415 unsupported_media`.
  - Uploading `pet_policy.md` → `added`, and the dog question was then answered from RW-399@v1. Re-upload → `unchanged`.
- **Bug found by smoke:** the uploaded RW-399 stayed in the index, and the next eval answered unsupported question d42 from it. Added an eval guard (refuse documents outside the seed corpus) and `test_eval_refuses_index_with_uploaded_documents`. Contaminated reports were discarded; all evidence was regenerated after `reset` + `seed`.
- **Evaluation evidence** (`docs/evidence/`): hashing dev/holdout and MiniLM dev/holdout. Numbers are in [EVALUATION_REPORT.md](EVALUATION_REPORT.md).
- **Delivery files:** `.env.example` (placeholders only), `Dockerfile` (non-root), `.dockerignore`, `compose.yaml` (`docker compose config` validated; loopback ports; health checks), `.github/workflows/ci.yml` (YAML parsed; fixture-only).
- **Not done:**
  - Docker build: the daemon was not running, and starting a shared daemon was out of scope.
  - Live Claude smoke: no spend authorisation.
  - The CI workflow had not run on GitHub yet (nothing pushed at that point, by instruction). It has since passed; see iteration 4.
- **Clean-copy check:**
  - Copied only the committable files (124 files, 2.2 MB; no `.venv`, `.runtime`, caches or `.env`) to an ignored folder inside the project.
  - Ran from there: `uv sync --frozen` (`.venv` 774 MB), seed (28 added, 131/131 vectors), ruff check, ruff format check (64 files), mypy (48 files, no issues).
  - pytest: **102 passed, 1 skipped** (e2e).
  - Holdout eval: identical to the committed evidence.
  - No sibling or parent paths are needed at runtime. The copy was deleted afterwards.
- **Final review:**
  - No secrets or personal details in tracked files.
  - No unused functions; the only two flagged are Pydantic validators.
  - All relative links in README and docs resolve.
  - Corrected doc claims against code: PDF count is 6, not 8; disabled uploads return 422; log redaction rather than trace redaction; the exact gate rule; venv sizes.

### Iteration 2: next steps from the first delivery (2026-12-22)
- **Live Claude evaluation: still blocked.** No credentials exist in the environment (no `ant` CLI, no `ANTHROPIC_API_KEY`, no `.env`). No calls were made.
- **Red-team supplement:** `data/fixtures/qa/qa_redteam_v1.jsonl`, 15 dev-only questions, version `97f3945bfd3a`.
  - Written before any code change.
  - The eval CLI gained `--dataset`, and IDs accept the `r` prefix.
  - Gate v1 failed 4 of 15 (r02, r04, r10 false abstention, r13).
- **Gate revision**, developed on dev and red-team data only:
  - `focus_question` ignores instruction-like sentences.
  - Flagged chunks are excluded from coverage, and terms found only in flagged text are not required.
  - A topic-spread ambiguity check: every term in ≥ 75 % of policy families → abstain without rewriting. New setting `POLICYLENS_MAX_TOPIC_SPREAD`.
  - The first flagged-chunk rule regressed dev question d39; it was refined before freezing.
- **Results:**
  - Dev: unchanged (2 known failures, 0 false abstentions).
  - Red-team: 15/15.
  - Holdout re-run once: abstention 8/10 → **9/10**; h25 fixed. h22 still fails, and the threshold was not lowered to catch it.
  - The holdout is disclosed as no longer blind for h22/h25.
  - MiniLM: the same pattern.
  - All evidence JSON was regenerated after `reset` + `seed`, and the fixture note now names the actual embedder.
- **Tests:** 108 passed (66 unit + 42 integration); ruff and strict mypy clean. New tests:
  - `test_focus_question_drops_instruction_sentences`
  - `test_gate_flags_questions_whose_terms_name_no_topic`
  - `test_topicless_question_abstains_as_ambiguous_without_rewriting`
  - `test_injected_prefix_neither_blocks_nor_steers_a_legitimate_question`
  - `test_flagged_text_neither_supports_nor_is_required`
  - `test_redteam_supplement_is_dev_only_and_labelled`
- **Browser e2e:** 6 passed. Chromium was installed into the ignored `data/cache/ms-playwright`, not the user-level cache.
  - The evaluation screenshot had captured loading skeletons, so the test now waits for the data grids before capturing. Screenshots were refreshed.
- **Environment note:** `.venv` had been removed between sessions and was rebuilt by `uv`.

### Iteration 3: live Claude smoke (2026-12-22)
- **Credentials.** The user put `ANTHROPIC_API_KEY` in `.env`. Only variable names were inspected; the key was never printed.
  - Free check: `models.retrieve("claude-opus-5-5")` succeeded.
  - `.env` is gitignored. Its mode is `-rw-r--r--`; I suggested `chmod 600`.
- **Spend approval.** The user approved within their $4.70 credit. Worst case was computed before running: about $0.09 per question for the baseline plus $0.50 for the advanced pipeline, so ≤ about $3 for 5 questions.
- **Single question** (`policylens ask … --json`): 1 call, 1,257 in / 247 out tokens, about $0.010, 4.0 s. 4/4 claims verified; cites LV-100 v2 only. Saved to `docs/evidence/live-ask-vacation.json`.
- **Added `policylens eval --ids`**, because the first 5 held-out questions are all answerable and would not test refusals. Test: `test_eval_ids_select_examples_and_reject_unknown`.
- **Live evaluation:** eval-20261222T094542Z-342398 on h05, h14, h20, h22, h25 (`docs/evidence/eval-live-claude-holdout5.json`).
  - PolicyLens passed 5/5. Baseline passed 4/5, citing HR-only CC-530 to an employee on h25.
  - h22, the remaining fixture failure, passed live: Claude asked which deadline was meant.
  - h14 used one verification-feedback regeneration. h20 and h25 used two Claude rewrites, then abstained at the gate.
  - 13 calls in total, about $0.078. p50 latency: 3.9 s advanced, 1.9 s baseline.
- **Total live spend in this build: about $0.09** (estimated from API token counts at list price).

### Iteration 4: license, first commit and push (2026-12-22)
- **User decisions:** MIT license; public repo `Abaidullah-Ramay/policylens` under the personal GitHub account.
- **License:** added `LICENSE` and set `license = "MIT"` in `pyproject.toml`. The Dockerfile now copies `LICENSE`, which the package build needs.
- **Repo:** `git init -b main` inside this project folder only; the parent remains untracked.
  - Initial commit: 130 files, 2.3 MB. Its ID was originally `a774bb2`; it is now `f6c0d07` after the author email was changed (below).
  - A dry run with a throwaway index confirmed that `.env`, `.venv`, `.runtime` and `data/cache` are ignored, and no key material is present.
- **Push:** the SSH key belongs to a different GitHub account, so the remote uses HTTPS with the GitHub CLI credential for this account, configured per command; no global git config was changed.
  - Adding the workflow file required the `workflow` token scope, which the user granted through a device sign-in.
- **First GitHub Actions run** ([run 51027367424](https://github.com/Abaidullah-Ramay/policylens/actions/runs/51027367424)): **success**.
  - Lint, format, mypy and pytest pass (109 passed, 1 skipped).
  - Seed and fixture eval reproduced the committed numbers exactly: dev 2 known failures (d04, d40), holdout abstention 9/10 (h22).
- **Author email hidden.** Both commits were rewritten to use the GitHub no-reply address (repo-local `user.email`; global git config unchanged) and force-pushed. The file contents are identical. The CI run above ran on the original commit IDs.
