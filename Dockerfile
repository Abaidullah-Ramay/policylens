# PolicyLens image: one image, two roles (API and Streamlit UI) selected by the command.
# Fixture mode by default; no credentials are baked in.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv

RUN useradd --create-home --uid 10001 policylens
WORKDIR /app

# Dependencies first for layer caching; the project itself is installed afterwards.
COPY pyproject.toml uv.lock .python-version README.md LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY data/fixtures ./data/fixtures
COPY .streamlit ./.streamlit
RUN uv sync --frozen --no-dev && mkdir -p /app/.runtime && chown -R policylens:policylens /app

USER policylens
ENV PATH="/app/.venv/bin:$PATH" \
    POLICYLENS_API_HOST=0.0.0.0

EXPOSE 8102 8502
# Seed is idempotent, so running it on every start is safe and keeps the volume consistent.
CMD ["sh", "-c", "policylens seed && policylens serve-api"]
