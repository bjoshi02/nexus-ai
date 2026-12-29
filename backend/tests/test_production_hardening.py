from unittest.mock import AsyncMock

import httpx
import pytest

from backend.app.core.config import settings
from backend.app.core.rate_limiter import (
    RATE_LIMITS,
    InMemoryRateLimiter,
    classify_request,
    rate_limiter,
)
from backend.app.main import app
from backend.app.services.llm_service import llm_service


# ---------------------------------------------------------------------------
# Rate limiter unit tests
# ---------------------------------------------------------------------------


def test_rate_limiter_allows_requests_within_limit():
    limiter = InMemoryRateLimiter()

    allowed, retry_after = limiter.check(
        key=("127.0.0.1", "chat"),
        limit=2,
        window_seconds=60,
        now=100,
    )

    assert allowed is True
    assert retry_after == 0


def test_rate_limiter_rejects_requests_over_limit():
    limiter = InMemoryRateLimiter()
    key = ("127.0.0.1", "chat")

    limiter.check(key, limit=1, window_seconds=60, now=100)

    allowed, retry_after = limiter.check(
        key,
        limit=1,
        window_seconds=60,
        now=105,
    )

    assert allowed is False
    assert retry_after == 55


def test_rate_limiter_allows_requests_after_window_expires():
    limiter = InMemoryRateLimiter()
    key = ("127.0.0.1", "chat")

    limiter.check(key, limit=1, window_seconds=60, now=100)

    allowed, retry_after = limiter.check(
        key,
        limit=1,
        window_seconds=60,
        now=161,
    )

    assert allowed is True
    assert retry_after == 0


def test_rate_limiter_tracks_clients_and_categories_separately():
    limiter = InMemoryRateLimiter()

    limiter.check(
        ("127.0.0.1", "chat"),
        limit=1,
        window_seconds=60,
        now=100,
    )

    different_client, _ = limiter.check(
        ("127.0.0.2", "chat"),
        limit=1,
        window_seconds=60,
        now=100,
    )

    different_category, _ = limiter.check(
        ("127.0.0.1", "rag_query"),
        limit=1,
        window_seconds=60,
        now=100,
    )

    assert different_client is True
    assert different_category is True


# ---------------------------------------------------------------------------
# Route classification tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "path", "expected"),
    [
        ("POST", "/api/v1/chat", "chat"),
        ("POST", "/api/v1/rag/query", "rag_query"),
        ("POST", "/api/v1/agent/query", "agent_query"),
        ("POST", "/api/v1/agent/approval", "agent_approval"),
        ("POST", "/api/v1/rag/ingest", "ingest"),
        ("GET", "/api/v1/chat", None),
        ("DELETE", "/api/v1/rag/index", None),
        ("POST", "/unknown", None),
    ],
)
def test_classify_request(method, path, expected):
    assert classify_request(method, path) == expected


# ---------------------------------------------------------------------------
# Production endpoint protection tests
# ---------------------------------------------------------------------------


@pytest.fixture
def production_environment(monkeypatch):
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    rate_limiter.reset()

    yield

    rate_limiter.reset()


@pytest.mark.asyncio
async def test_production_disables_document_ingestion(production_environment):
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.post("/api/v1/rag/ingest")

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "FORBIDDEN"


@pytest.mark.asyncio
async def test_production_disables_index_deletion(production_environment):
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.delete("/api/v1/rag/index")

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "FORBIDDEN"


@pytest.mark.asyncio
async def test_production_disables_document_deletion(production_environment):
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.delete(
            "/api/v1/rag/documents/test-file-id"
        )

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "FORBIDDEN"


@pytest.mark.asyncio
async def test_production_hides_metrics_endpoint(production_environment):
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/metrics")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"


@pytest.mark.asyncio
async def test_production_keeps_health_endpoint_available(
    production_environment,
):
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200


# ---------------------------------------------------------------------------
# HTTP rate-limit integration test
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_endpoint_returns_429_when_rate_limit_exceeded(
    monkeypatch,
):
    rate_limiter.reset()
    monkeypatch.setitem(RATE_LIMITS, "chat", (1, 60))
    monkeypatch.setattr(
        llm_service,
        "generate_response",
        AsyncMock(return_value="Test response"),
    )

    transport = httpx.ASGITransport(app=app)

    try:
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            first = await client.post(
                "/api/v1/chat",
                json={"message": "Hello"},
            )
            second = await client.post(
                "/api/v1/chat",
                json={"message": "Hello again"},
            )

        assert first.status_code == 200
        assert second.status_code == 429
        assert second.json()["error"]["code"] == "RATE_LIMITED"
        assert int(second.headers["Retry-After"]) > 0
        assert second.headers.get("X-Request-ID")

    finally:
        rate_limiter.reset()
