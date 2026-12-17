FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

COPY pyproject.toml uv.lock ./
COPY src ./src
COPY demo/sample_events.jsonl ./demo/sample_events.jsonl

RUN uv sync --frozen --no-dev --group serve \
    && useradd --create-home --shell /bin/sh appuser \
    && chown -R appuser:appuser /app

USER appuser

RUN uv run --no-sync python -c "from semtriage.index import bm25_encoder; bm25_encoder()(['warmup'])"

EXPOSE 8000

CMD ["sh", "-c", "uv run --no-sync python -m semtriage.seed_demo && exec uv run --no-sync semtriage-api --host 0.0.0.0 --port 8000"]
