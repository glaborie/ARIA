# =============================================================================
# ARIA — Dockerfile
# H:\Training\AI_Engineering\ARIA\Dockerfile
# Minimal dev image for aria-api. Swap to multi-stage for prod.
# =============================================================================

FROM python:3.12-slim

WORKDIR /app

# System deps for presidio (spaCy), psycopg2
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps
COPY pyproject.toml ./
RUN pip install --no-cache-dir -e ".[dev]"

# Download spaCy model for PII detection (presidio)
RUN python -m spacy download en_core_web_sm

# Copy source (hot-reload via volume mount in dev)
COPY . .

EXPOSE 8000

ENV GIT_PYTHON_REFRESH=quiet
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload", "--reload-dir", "/app/api", "--reload-dir", "/app/agents", "--reload-dir", "/app/skills", "--reload-dir", "/app/bus", "--reload-dir", "/app/guardrails", "--reload-dir", "/app/observability"]
