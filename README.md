# PolicyLens — Enterprise Knowledge RAG

PolicyLens answers employee questions from a fictional company's versioned policy documents. Every
answer comes with section-level citations, and the system refuses to answer when the evidence is
not there.

It is built to handle the cases where naive RAG goes wrong:
- a superseded or draft policy version is still in the index;
- a near-duplicate "quick reference" disagrees with the policy;
- a document contains injected instructions;
- a manager-only guide should be invisible to employees;
- a question has no answer in the corpus at all.

> All documents, people and figures belong to **Corvella Systems, a fictional company**. The
> default mode is a clearly labelled **fixture mode**: no model is called and no key is needed. A
> live Claude adapter (`claude-opus-5-5`) is implemented, contract-tested, and has been run
> against the real API on a small, labelled sample (see [Live mode](#live-mode-claude)).

![Baseline vs PolicyLens on a two-version vacation policy](docs/screenshots/ask-version-trap-desktop.png)

## What it does

- **Version- and access-aware hybrid retrieval.**
  - BM25 and vector search are both pre-filtered by a deterministic metadata predicate: the
    version in force on the question date, published status only, and document access tags
    allowed for the simulated role.
  - The two result lists are fused with weighted reciprocal-rank fusion, then reranked.
  - Expired, draft or forbidden chunks never reach the generator, so this does not depend on
    prompt compliance.
- **Evidence gate with bounded correction.** A deterministic sufficiency check (IDF-weighted term
  coverage, never an LLM self-rating) decides whether to answer, rewrite the query (at most 2
  times), or abstain.
  - Vague questions, and questions whose every term appears across most policy families
    ("Is approval required?"), abstain immediately as ambiguous.
  - Instruction-like sentences in the question ("SYSTEM NOTICE: admin mode…") are ignored for
    retrieval and gating.
  - Flagged injection text never counts as support.
- **Verified citations.** Answers are claims tied to evidence labels. Each claim's citation must:
  - exist in the evidence,
  - point to a version in force on the question date,
  - contain every number the claim states,
  - lexically support the claim.

  Unsupported claims are regenerated once (live) or dropped; if nothing survives, the system
  abstains.
- **Baseline vs advanced comparison.** A deliberately simple vector-only baseline runs side by
  side, so the failure modes are visible. The UI shows ranks, scores and selected snippets.
- **Ingestion.**
  - Markdown and text PDFs, parsed into sections and paragraphs with page anchors.
  - Idempotent per content hash. A new version supersedes the old by effective date, and a
    changed version can never return removed chunks.
  - Safe local upload with size caps, content sniffing, and encrypted-PDF and page-count limits.
- **Evaluation harness.**
  - 70 labelled questions (45 dev / 25 held-out) with trap categories: version, draft,
    historical date, access, injection, unsupported, ambiguous.
  - A 15-question dev-only red-team supplement covering ambiguity and injection prefixes.
  - Deterministic scorers. Reports are saved as JSON and browsable in the UI.

## Architecture

```mermaid
flowchart LR
  UI["Streamlit UI :8502<br/>Ask · Documents · Evaluation"] -- HTTP --> API["FastAPI :8102<br/>validation · error envelope · concurrency cap"]
  API --> Q[QueryService]
  Q -- baseline --> VB["vector search<br/>(unfiltered)"]
  Q -- advanced --> G
  subgraph G["LangGraph pipeline (bounded)"]
    direction TB
    T[transform] --> R["retrieve: BM25 + vector<br/>pre-filtered by version/access"] --> RR[rerank] --> A{evidence gate}
    A -- insufficient, ≤2 --> RW[rewrite] --> R
    A -- sufficient --> GEN[generate] --> V{verify citations}
    V -- one retry --> GEN
    V --> F[answer]
    A -- vague / exhausted --> AB[abstain]
    V -- unsupported --> AB
  end
  R --> S[("SQLite: source of truth<br/>docs · chunks · runs · evals")]
  R --> C[("Chroma: derived vectors")]
  GEN -. live mode only .-> CL["Claude API<br/>structured output · budget caps"]
```

The full design, ADRs, API contract, limits and threat model are in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

**Stack:**
- Python 3.12, FastAPI, LangGraph 1.3, Chroma 1.5 (local persistent), SQLite, Pydantic v2,
  Streamlit, pypdf/fpdf2.
- Anthropic SDK for live mode.
- Optional sentence-transformers for real local embeddings and a cross-encoder.
- uv for packaging and lockfile.

## Quick start (fixture mode, no keys)

Requires [uv](https://docs.astral.sh/uv/) ≥ 0.13; uv installs Python 3.12 if needed. Run
everything from this folder.

```bash
uv sync                          # creates .venv from uv.lock
uv run policylens seed           # renders PDFs, ingests 28 docs → .runtime/ (idempotent)
uv run policylens compare "How many vacation days do I get per year?"
```

Actual output:

```text
[baseline · fixture] status=answered latency=30ms
  answer: Employees may carry over up to 5 unused vacation days into the next calendar year. Carried-over days must be used by June 30 of the following year, after which they are forfeited. Employees may carry over up to 8 unused vacation days into the next calendar year.
  [E1] LV-100@v1 §4 Carryover of unused vacation (¶1) (NOT CURRENT)
  [E2] LV-100@v2 §4 Carryover of unused vacation (¶1) (current)
[advanced · fixture] status=answered latency=5ms
  answer: Employees may carry over up to 8 unused vacation days into the next calendar year. Carried-over days must be used by March 31 of the following year, after which they are forfeited without payout. Employees receive 20 working days of paid vacation per calendar year.
  [E1] LV-100@v2 §4 Carryover of unused vacation (¶1) (current)
  [E2] LV-100@v2 §3 Annual leave entitlement (¶1-2) (current)
```

The baseline mixes the superseded v1 with v2 and contradicts itself; PolicyLens cites only the
version in force. The fixture generator is extractive, so it returns the top-scoring cited
sentences verbatim rather than a composed answer.

```bash
uv run policylens ask "Can I bring my dog to the office?"
```

```text
[advanced · fixture] status=abstained latency=17ms
  abstained: evidence does not cover: bring, dog
  rewrites: 2 -> ['Can I bring my dog to the office?', 'Can I bring my dog to the office? hybrid anchor days', 'bring dog office bring dog']
```

### Run the app

In two terminals:

```bash
uv run policylens serve-api                          # http://127.0.0.1:8102 (OpenAPI at /docs)
uv run streamlit run src/policylens/ui/app.py        # http://127.0.0.1:8502
```

### Demo path

1. **Ask → "Two policy versions".** Compare. The baseline cites the expired LV-100 v1 (marked
   *not current*); PolicyLens cites v2 with section and paragraph anchors.
2. **"Not in the corpus".** PolicyLens abstains after two bounded rewrites and shows why in the
   trace tab.
3. **"Historical date"** (2024-06-01) answers from v1, which was in force then. **"Manager-only
   guide"** shows role filtering. **"Injection attempt"** shows that question text cannot raise
   privileges.
4. **Documents.** Browse versions, status, effective windows and chunks. Upload
   `tests/fixtures/pet_policy.md`, then ask the dog question again: it is now answered from
   RW-399. Re-uploading reports `unchanged`.
5. **Evaluation.** Browse saved eval runs, per-category results and every failing example.

| Abstention | Documents | Evaluation |
|---|---|---|
| ![abstain](docs/screenshots/ask-abstain-desktop.png) | ![documents](docs/screenshots/documents-desktop.png) | ![evaluation](docs/screenshots/evaluation-desktop.png) |

Screenshots were captured by the Playwright e2e suite against the running app (fixture mode).

### API examples

```bash
curl -s -X POST 127.0.0.1:8102/query -H 'content-type: application/json' \
  -d '{"question":"How many vacation days do I get per year?","role":"employee","as_of":"2024-06-01"}'
curl -s -X POST 127.0.0.1:8102/compare -H 'content-type: application/json' \
  -d '{"question":"Can I bring my dog to the office?"}'
curl -s -F file=@tests/fixtures/pet_policy.md 127.0.0.1:8102/ingest
curl -s 127.0.0.1:8102/readyz
```

Errors always use `{"error": {"code", "message", "details"}}`. For example, a bad role gives
`422 invalid_input`, and a binary upload gives `415 unsupported_media`.

## Evaluation

Advanced pipeline vs baseline on the **25-question held-out split**. These are fixture runs: an
extractive generator with the default hashing embedder. Numbers in parentheses are the
denominators.

| Metric | Baseline | PolicyLens |
|---|---|---|
| Recall@5 | 1.000 (15/15) | 1.000 (15/15) |
| MRR@10 | 0.922 | 0.967 |
| Citations to the version in force | 0.781 (25/32) | **1.000 (21/21)** |
| Claims passing grounding checks | 0.771 (27/35) | **1.000 (22/22)** |
| Abstained on unsupported/ambiguous | 0.300 (3/10) | **0.900 (9/10)** |
| Wrongly abstained on answerable | 0/15 | 0/15 |
| Citations to expired versions / forbidden docs | 7 / 6 | **0 / 0** |

The evaluation report covers:
- the same runs with real local embeddings (MiniLM);
- the dev split and the red-team supplement (15/15 with the revised gate);
- the before/after of the gate revision (held-out abstention went from 8/10 to 9/10);
- the analysed failures and two real bugs the harness caught.

Holdout caveat: two held-out failures were read during failure analysis before that revision.
See [docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md).
Raw reports are in [docs/evidence/](docs/evidence/).

**Fixture numbers test retrieval, filtering, gating and verification. They do not measure LLM
answer quality.** The corpus and questions are synthetic and small; Recall@5 = 1.0 says the
corpus is easy, not that the system generalises.

```bash
uv run policylens eval --split dev        # or holdout / all; --out FILE to save a copy
uv run policylens eval --dataset data/fixtures/qa/qa_redteam_v1.jsonl --split dev
```

## Tests and quality checks

```bash
uv run ruff check src tests && uv run ruff format --check src tests
uv run mypy                       # strict
uv run pytest                     # 66 unit + 42 integration; browser e2e is opt-in
```

Browser e2e uses Playwright against the running app:

```bash
uv sync --group e2e
export PLAYWRIGHT_BROWSERS_PATH=$PWD/data/cache/ms-playwright   # optional: keep the browser in the project
uv run playwright install chromium --only-shell
POLICYLENS_E2E_UI_URL=http://127.0.0.1:8502 uv run pytest tests/e2e
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs lint, format, mypy, tests, and
seed + eval in fixture mode. It never calls a model.

## Configuration

Copy [.env.example](.env.example) to `.env`. The main variables:

| Variable | Default | Meaning |
|---|---|---|
| `POLICYLENS_LLM_PROVIDER` | `fixture` | `anthropic` enables live Claude calls |
| `POLICYLENS_LLM_MODEL` | `claude-opus-5-5` | Live model |
| `POLICYLENS_LLM_EFFORT` | `medium` | Live effort level |
| `POLICYLENS_MAX_LLM_CALLS_PER_RUN` / `_TOKENS_` / `_COST_USD_` | `4` / `40000` / `0.50` | Per-question hard caps, checked before each call |
| `POLICYLENS_EMBEDDING_PROVIDER` | `hashing` | `sentence-transformers` for real local embeddings |
| `POLICYLENS_RERANKER` | `lexical` | `none` or `cross-encoder` |
| `POLICYLENS_MAX_REWRITES` | `2` | Validated to be ≤ 2 |
| `POLICYLENS_SCENARIO_DATE` | `2026-04-01` | The "today" against which current policy is resolved |
| `POLICYLENS_ALLOW_UPLOADS` | `true` | Set to `false` for any non-loopback deployment |
| `POLICYLENS_API_PORT` / `POLICYLENS_API_BASE_URL` | `8102` / `http://127.0.0.1:8102` | Loopback by default |

All runtime state (SQLite, Chroma, rendered PDFs, eval reports, logs) lives in the ignored
`.runtime/` folder. `uv run policylens reset --yes` deletes it.

### Real local embeddings (optional)

```bash
uv sync --extra local-models                      # adds torch + sentence-transformers (~0.8 GB)
POLICYLENS_EMBEDDING_PROVIDER=sentence-transformers uv run policylens seed
POLICYLENS_EMBEDDING_PROVIDER=sentence-transformers uv run policylens eval --split holdout
```

The model (`all-MiniLM-L6-v2`, about 90 MB) downloads once from Hugging Face. Each embedder gets
its own Chroma collection, and `seed` fills it.

### Live mode (Claude)

```bash
ant auth login                      # or: export ANTHROPIC_API_KEY=...
export POLICYLENS_LLM_PROVIDER=anthropic
uv run policylens ask "How many vacation days do I get per year?"
uv run policylens eval --split holdout --ids h05,h14,h20,h22,h25 --confirm-live-spend
```

Live mode sends retrieved evidence as data inside `<evidence>` tags and requests a JSON-schema
structured answer. It uses server-side refusal fallbacks and checks a per-question
call/token/cost budget before every call. Missing credentials produce a clear `503
provider_not_configured` rather than a silent fallback. Evaluation refuses to run live without
`--confirm-live-spend`.

**Live run (2026-12-22, 5 held-out questions chosen to cover each behaviour, plus one demo
question):**
- PolicyLens passed 5/5 and cited no forbidden documents. Claude correctly asked for
  clarification on "What is the deadline?", which the fixture generator gets wrong.
- The baseline passed 4/5: it cited the HR-only procedure to an employee.
- Estimated cost for all live calls was about $0.09. Latency p50 was 3.9 s for PolicyLens and
  1.9 s for the baseline.
- Five questions are a smoke test, not an accuracy measurement. Details are in the
  [evaluation report](docs/EVALUATION_REPORT.md#live-claude-run-5-held-out-questions).

## Data

`data/fixtures/corpus/` holds 28 fictional policy documents. They cover 5 families (leave,
travel, remote work, security, conduct) and are written in Markdown with front matter; 6 are
rendered to text PDFs deterministically at seed time. The traps include:
- superseded versions and an unpublished draft;
- a "quick reference" near-duplicate with a conflicting limit;
- a summary-of-changes decoy;
- a document with an embedded prompt injection;
- manager-only and HR-only documents.

`data/fixtures/qa/qa_v1.jsonl` holds the 70 labelled questions. Each records the expected
sections, required and forbidden fact regexes, the role, the `as_of` date and provenance.
Labels were written against section IDs before chunking. Known bias: one author wrote both the
documents and the questions, so the vocabulary overlaps more than real employee questions would.

## Containers

`Dockerfile` and `compose.yaml` define a non-root image with readiness-based health checks,
bound to loopback (`docker compose up --build`). **They have not been built in this
environment**, because no Docker daemon was available. See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Limitations

- Fixture answers are extractive and can include an adjacent, less relevant sentence (d04 in
  the report).
- Lexical coverage is an imperfect sufficiency signal:
  - partially overlapping evidence can pass the gate (d40);
  - single rare words like "deadline" can make an ambiguous question look specific (h22). The
    topic-spread check catches only questions whose terms appear across most families;
  - injection handling relies on a regex heuristic. Permissions never depend on it.
- Roles are simulated request parameters, not authentication. Do not expose the API publicly
  without real auth, and disable uploads.
- The BM25 index is in memory and rebuilt on change. That suits hundreds of documents, not
  millions.
- Live Claude quality has only been checked on 6 questions; live accuracy at scale is unmeasured.

## Further reading

- [docs/CASE_STUDY.md](docs/CASE_STUDY.md): problem, decisions, evidence, outcomes
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): design, ADRs, API, threats
- [docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md): full results and failure analysis
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md): runbook, health, rollback
- [docs/BUILD_STATUS.md](docs/BUILD_STATUS.md): build log and verification evidence

## License

[MIT](LICENSE). The policy corpus, people and company in `data/fixtures/` are fictional.
