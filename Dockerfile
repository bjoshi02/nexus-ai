FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

RUN groupadd --system nexus && \
    useradd --system --gid nexus --home-dir /app nexus

COPY backend/requirements-cloud.txt /app/backend/requirements-cloud.txt

RUN pip install --no-cache-dir \
    -r /app/backend/requirements-cloud.txt

COPY --chown=nexus:nexus backend/app /app/backend/app

COPY --chown=nexus:nexus \
    infrastructure/postgres/migrations \
    /app/infrastructure/postgres/migrations

USER nexus

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
