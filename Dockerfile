FROM python:3.13-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.12.15 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock ./

# The gateway and the simulated worker
FROM base AS app
RUN uv sync --locked --no-dev
COPY gateway gateway
COPY simworker simworker
USER nobody
CMD ["uvicorn", "gateway.main:app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]

# Everything above plus tests, benchmarks and the demo
FROM base AS dev
RUN uv sync --locked
COPY . .
CMD ["pytest", "-n", "4"]
