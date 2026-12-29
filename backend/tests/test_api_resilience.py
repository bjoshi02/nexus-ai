from unittest.mock import AsyncMock

import httpx

from backend.app.api import agent as agent_api

from backend.app.services.conversation_service import conversation_service
from backend.app.rag.rag_pipeline import rag_pipeline
from backend.app.services.llm_service import llm_service
import pytest

from backend.app.main import app


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.asyncio
async def test_health_endpoint_returns_request_id():

    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:

        response = await client.get("/health")

    assert response.status_code == 200
    assert response.headers.get("X-Request-ID")

    assert response.json()["status"] == "UP"


@pytest.mark.asyncio
async def test_rag_rejects_empty_question():

    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:

        response = await client.post(
            "/api/v1/rag/query",
            json={"question": "   "},
        )

    assert response.status_code == 422

    body = response.json()

    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert body["error"]["message"] == "Request validation failed."
    assert body["error"]["details"]
    assert body["error"]["request_id"]

    assert response.headers.get("X-Request-ID") == (
        body["error"]["request_id"]
    )


@pytest.mark.asyncio
async def test_rag_rejects_unknown_request_fields():

    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:

        response = await client.post(
            "/api/v1/rag/query",
            json={
                "question": "What is NexusAI?",
                "unknown_field": "unexpected",
            },
        )

    assert response.status_code == 422

    assert (
        response.json()["error"]["code"]
        == "VALIDATION_ERROR"
    )


@pytest.mark.asyncio
async def test_agent_rejects_unknown_request_fields():

    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:

        response = await client.post(
            "/api/v1/agent/query",
            json={
                "question": "Hello",
                "unknown_field": "unexpected",
            },
        )

    assert response.status_code == 422

    assert (
        response.json()["error"]["code"]
        == "VALIDATION_ERROR"
    )


@pytest.mark.asyncio
async def test_unknown_route_returns_standardized_error():

    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:

        response = await client.get(
            "/api/v1/nonexistent"
        )

    assert response.status_code == 404

    body = response.json()

    assert body["error"]["code"] == "NOT_FOUND"
    assert body["error"]["request_id"]

@pytest.mark.asyncio
async def test_agent_timeout_returns_504(monkeypatch):

    # Prevent the test from initializing the real LangGraph agent.
    monkeypatch.setattr(
        agent_api,
        "create_api_agent",
        lambda: object(),
    )

    # Simulate a timeout during conversation execution.
    monkeypatch.setattr(
        conversation_service,
        "execute",
        AsyncMock(
            side_effect=httpx.ReadTimeout("Agent timed out")
        ),
    )

    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:

        response = await client.post(
            "/api/v1/agent/query",
            json={"question": "Test timeout"},
        )

    assert response.status_code == 504
    assert response.json()["error"]["code"] == "GATEWAY_TIMEOUT"


@pytest.mark.asyncio
async def test_rag_timeout_returns_504(monkeypatch):

    monkeypatch.setattr(
        rag_pipeline,
        "query",
        AsyncMock(
            side_effect=httpx.ReadTimeout("RAG timed out")
        ),
    )

    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:

        response = await client.post(
            "/api/v1/rag/query",
            json={"question": "Test timeout"},
        )

    assert response.status_code == 504
    assert response.json()["error"]["code"] == "GATEWAY_TIMEOUT"


@pytest.mark.asyncio
async def test_chat_timeout_returns_504(monkeypatch):

    monkeypatch.setattr(
        llm_service,
        "generate_response",
        AsyncMock(
            side_effect=httpx.ReadTimeout("Chat timed out")
        ),
    )

    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:

        response = await client.post(
            "/api/v1/chat",
            json={"message": "Test timeout"},
        )

    assert response.status_code == 504
    assert response.json()["error"]["code"] == "GATEWAY_TIMEOUT"

@pytest.mark.asyncio
async def test_agent_provider_failure_returns_502(monkeypatch):

    monkeypatch.setattr(
        agent_api,
        "create_api_agent",
        lambda: object(),
    )

    monkeypatch.setattr(
        conversation_service,
        "execute",
        AsyncMock(
            side_effect=httpx.ConnectError(
                "Provider unavailable"
            )
        ),
    )

    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:

        response = await client.post(
            "/api/v1/agent/query",
            json={"question": "Test provider failure"},
        )

    assert response.status_code == 502

    body = response.json()

    assert body["error"]["code"] == "BAD_GATEWAY"
    assert body["error"]["message"] == (
        "Unable to communicate with agent provider"
    )
    assert body["error"]["request_id"]
    assert response.headers.get("X-Request-ID") == (
        body["error"]["request_id"]
    )


@pytest.mark.asyncio
async def test_agent_unexpected_failure_returns_500(monkeypatch):

    monkeypatch.setattr(
        agent_api,
        "create_api_agent",
        lambda: object(),
    )

    monkeypatch.setattr(
        conversation_service,
        "execute",
        AsyncMock(
            side_effect=ValueError(
                "Internal implementation detail"
            )
        ),
    )

    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:

        response = await client.post(
            "/api/v1/agent/query",
            json={"question": "Test unexpected failure"},
        )

    assert response.status_code == 500

    body = response.json()

    assert body["error"]["code"] == "INTERNAL_SERVER_ERROR"
    assert body["error"]["message"] == (
        "Unable to complete agent request"
    )
    assert "Internal implementation detail" not in str(body)
    assert body["error"]["request_id"]
    assert response.headers.get("X-Request-ID") == (
        body["error"]["request_id"]
    )
