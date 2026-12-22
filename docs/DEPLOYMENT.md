# Deployment and runbook — PolicyLens

**Status:** PolicyLens has only been run locally on loopback: uv, the API on 127.0.0.1:8102 and
the UI on 127.0.0.1:8502. It has **not been deployed anywhere**. The container files below
are written and their compose configuration is validated (`docker compose config`). The image
itself **has not been built**, because no Docker daemon was available during the build session.

## Requirements

- Python 3.12 (pinned in `.python-version`; uv installs it if missing), uv ≥ 0.13.
- About 775 MB for the default `.venv` (dev tools included). The optional `local-models` extra adds torch and
  sentence-transformers (the `.venv` grows to about 1.6 GB) plus a ~90 MB model download.
- No network access is needed in fixture mode. Live mode needs HTTPS egress to
  `api.anthropic.com` only.

## Local process run (verified)

```bash
uv sync
uv run policylens seed
uv run policylens serve-api &                         # 127.0.0.1:8102
uv run streamlit run src/policylens/ui/app.py         # 127.0.0.1:8502 (.streamlit/config.toml)
```

## Containers (not yet built)

```bash
docker compose up --build              # project name: policylens-02
# UI  http://127.0.0.1:8502    API  http://127.0.0.1:8102/docs
docker compose down                    # keep data;  add -v to drop the runtime volume
```

- One image runs two services. The `api` container seeds on start (idempotent), then serves.
  The `ui` container starts only once the API's `/readyz` health check passes.
- The image runs as non-root user `policylens` (uid 10001). Runtime state lives in the named
  volume `policylens-runtime` mounted at `/app/.runtime`.
- Published ports bind to `127.0.0.1` on the host. Inside the network, containers listen on
  `0.0.0.0`.
- `POLICYLENS_ALLOW_UPLOADS` defaults to **false** in compose. Live mode reads
  `POLICYLENS_LLM_PROVIDER` and `ANTHROPIC_API_KEY` from your shell; nothing is baked into the
  image. (The `ant auth login` profile lives on the host and is not visible to the container, so
  containers need an API key.)

## Health and readiness

| Probe | Meaning |
|---|---|
| `GET /healthz` | The process is up (liveness) |
| `GET /readyz` | 200 only if the index has documents **and** SQLite chunk count equals Chroma vector count; 503 with a `problems` list otherwise |
| Streamlit `/_stcore/health` | The UI process is up; the UI shows an error banner if the API is unreachable |

If `/readyz` returns 503 with "out of sync", run `policylens sync` (or `seed`) to re-embed missing
chunks and delete orphan vectors from the SQLite source of truth.

## Operations

| Task | Command |
|---|---|
| Re-seed (no-op if unchanged) | `uv run policylens seed` |
| Repair vectors | `uv run policylens sync` |
| Wipe local state | `uv run policylens reset --yes` (refuses paths outside the project) |
| Evaluate | `uv run policylens eval --split holdout` (refuses an index containing uploads or out of sync) |
| Logs | stdout/stderr. Question text in logs is truncated and redacted (emails, card-like numbers) |

## Rollback

- **Code.** Redeploy the previous image tag or commit; the SQLite schema has no migrations yet
  (v1).
- **Data.** SQLite is the source of truth and Chroma is derived. To recover from a bad index,
  stop the API, restore or delete `.runtime/`, run `seed`, and confirm `/readyz` returns 200.
  Seed documents are rebuilt from `data/fixtures/`; uploaded documents are not, so back up
  `.runtime/policylens.sqlite3` if uploads matter.
- **Config.** Every setting is an environment variable. To leave live mode, unset
  `POLICYLENS_LLM_PROVIDER`; the app falls back to fixture mode with no other change.

## Before any shared or public deployment

This is a portfolio demo with **simulated roles**. Before exposing it beyond loopback:

1. Put real authentication in front of it, and derive the role from identity, not from the
   request body.
2. Keep `POLICYLENS_ALLOW_UPLOADS=false`, or run ingestion in a sandbox: pypdf parses
   untrusted PDFs in-process.
3. Use TLS, rate limiting at the proxy, and a secret manager for `ANTHROPIC_API_KEY`. Keep the
   per-run cost caps, and set a provider-side spend limit.
4. Use one API worker per runtime volume: SQLite is in WAL mode with an in-process lock, so it
   is not designed for multiple writers across hosts.
