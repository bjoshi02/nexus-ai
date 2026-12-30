import asyncio

import httpx
import pytest

from backend.app.core import health_checks
from backend.app.main import app


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def healthy_check():
    return None


@pytest.mark.asyncio
async def test_liveness_endpoint_does_not_depend_on_providers():
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/health/live")

    assert response.status_code == 200
    assert response.json()["status"] == "UP"
    assert response.headers.get("X-Request-ID")


@pytest.mark.asyncio
async def test_legacy_health_endpoint_remains_compatible():
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "UP",
        "application": "NexusAI",
        "version": "0.1.0",
    }


@pytest.mark.asyncio
async def test_readiness_returns_200_when_all_dependencies_are_healthy(
    monkeypatch,
):
    monkeypatch.setattr(
        health_checks.settings,
        "AGENT_ENGINE",
        "langgraph",
    )

    monkeypatch.setattr(
        health_checks,
        "check_database",
        healthy_check,
    )
    monkeypatch.setattr(
        health_checks,
        "check_checkpoint_database",
        healthy_check,
    )
    monkeypatch.setattr(
        health_checks,
        "check_llm_provider",
        healthy_check,
    )
    monkeypatch.setattr(
        health_checks,
        "check_embedding_provider",
        healthy_check,
    )

    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/health/ready")

    assert response.status_code == 200

    body = response.json()

    assert body["checks"]["agent_llm_provider"]["status"] == "UP"
    assert body["status"] == "UP"
    assert body["checks"]["database"]["status"] == "UP"
    assert body["checks"]["checkpoint_database"]["status"] == "UP"
    assert body["checks"]["llm_provider"]["status"] == "UP"
    assert body["checks"]["embedding_provider"]["status"] == "UP"


@pytest.mark.asyncio
async def test_readiness_returns_503_when_dependency_is_down(
    monkeypatch,
):
    async def unavailable_check():
        raise RuntimeError("Private connection details")

    monkeypatch.setattr(
        health_checks.settings,
        "AGENT_ENGINE",
        "custom",
    )
    monkeypatch.setattr(
        health_checks,
        "check_database",
        healthy_check,
    )
    monkeypatch.setattr(
        health_checks,
        "check_llm_provider",
        unavailable_check,
    )
    monkeypatch.setattr(
        health_checks,
        "check_embedding_provider",
        healthy_check,
    )
    monkeypatch.setattr(
        health_checks,
        "check_agent_llm_provider",
        healthy_check,
    )

    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/health/ready")

    assert response.status_code == 503

    body = response.json()

    assert body["status"] == "DOWN"
    assert body["checks"]["llm_provider"]["status"] == "DOWN"
    assert "Private connection details" not in response.text


@pytest.mark.asyncio
async def test_checkpoint_check_is_skipped_for_custom_agent_engine(
    monkeypatch,
):
    monkeypatch.setattr(
        health_checks.settings,
        "AGENT_ENGINE",
        "custom",
    )
    monkeypatch.setattr(
        health_checks,
        "check_database",
        healthy_check,
    )
    monkeypatch.setattr(
        health_checks,
        "check_llm_provider",
        healthy_check,
    )
    monkeypatch.setattr(
        health_checks,
        "check_embedding_provider",
        healthy_check,
    )
    monkeypatch.setattr(
        health_checks,
        "check_agent_llm_provider",
        healthy_check,
    )

    report = await health_checks.readiness_report()

    assert report["checks"]["agent_llm_provider"]["status"] == "UP"
    assert report["status"] == "UP"
    assert "checkpoint_database" not in report["checks"]


@pytest.mark.asyncio
async def test_readiness_check_times_out(monkeypatch):
    async def slow_check():
        await asyncio.sleep(0.1)

    monkeypatch.setattr(
        health_checks,
        "HEALTH_CHECK_TIMEOUT_SECONDS",
        0.01,
    )

    result = await health_checks._run_check(
        "slow_dependency",
        slow_check,
    )

    assert result["status"] == "DOWN"
    assert result["duration_ms"] < 100

@pytest.mark.asyncio
async def test_readiness_returns_503_when_agent_llm_is_down(
    monkeypatch,
):
    async def unavailable_check():
        raise RuntimeError("Agent model unavailable")

    monkeypatch.setattr(
        health_checks.settings,
        "AGENT_ENGINE",
        "custom",
    )
    monkeypatch.setattr(
        health_checks,
        "check_database",
        healthy_check,
    )
    monkeypatch.setattr(
        health_checks,
        "check_llm_provider",
        healthy_check,
    )
    monkeypatch.setattr(
        health_checks,
        "check_agent_llm_provider",
        unavailable_check,
    )
    monkeypatch.setattr(
        health_checks,
        "check_embedding_provider",
        healthy_check,
    )

    report = await health_checks.readiness_report()

    assert report["status"] == "DOWN"
    assert report["checks"]["agent_llm_provider"]["status"] == "DOWN"
