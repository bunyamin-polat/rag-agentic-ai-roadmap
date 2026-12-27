# Build it in the root of the repository, because the service uses the shared code and the documents:
#   docker build -f 10-production/brightleaf-api/Dockerfile -t brightleaf-api .
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv
WORKDIR /app

# The libraries first: this slow step runs again only when they change.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-default-groups --group api --no-managed-python --compile-bytecode

COPY 02-rag-fundamentals/data/handbook.md 02-rag-fundamentals/data/it_faq.html ./02-rag-fundamentals/data/
COPY 10-production/data/answer_tests.json ./10-production/data/
COPY 10-production/brightleaf-api/*.py ./10-production/brightleaf-api/

# The service runs without administrator rights, and may only write its traces.
RUN mkdir 10-production/brightleaf-api/.cache && chown 1000 10-production/brightleaf-api/.cache
USER 1000

# Ollama runs outside of the container, on the same computer or on another one.
ENV OLLAMA_HOST=http://host.docker.internal:11434
WORKDIR /app/10-production/brightleaf-api
EXPOSE 7873
CMD ["/app/.venv/bin/uvicorn", "app:api", "--host", "0.0.0.0", "--port", "7873"]
