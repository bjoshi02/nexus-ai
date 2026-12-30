import asyncio
from unittest.mock import AsyncMock
import json

import httpx
import pytest

from backend.app.core.config import settings
from backend.app.services.embedding_service import EmbeddingService


def make_service():
    service = EmbeddingService.__new__(EmbeddingService)
    service.provider = "gemini"
    service.model = "gemini-embedding-001"
    service.batch_size = 32
    service.client = AsyncMock()
    return service


def make_response(status_code, headers=None, values=None):
    payload = {}

    if values is not None:
        payload = {"embedding": {"values": values}}

    return httpx.Response(
        status_code=status_code,
        headers=headers or {},
        content=json.dumps(payload, allow_nan=True),
        request=httpx.Request(
            "POST",
            "https://example.test/embed",
        ),
    )


@pytest.fixture
def no_wait(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr(
        "backend.app.services.embedding_service.asyncio.sleep",
        sleep,
    )
    return sleep


@pytest.mark.asyncio
async def test_gemini_retries_429_then_succeeds(no_wait):
    service = make_service()

    service.client.post.side_effect = [
        make_response(429),
        make_response(200, values=[0.1] * 768),
    ]

    result = await service._generate_gemini_embedding(
        "document",
        "RETRIEVAL_DOCUMENT",
    )

    assert result == [0.1] * 768
    assert service.client.post.await_count == 2
    no_wait.assert_awaited_once_with(1.0)


@pytest.mark.asyncio
async def test_gemini_retries_503_then_succeeds(no_wait):
    service = make_service()

    service.client.post.side_effect = [
        make_response(503),
        make_response(200, values=[0.1] * 768),
    ]

    result = await service._generate_gemini_embedding(
        "document",
        "RETRIEVAL_DOCUMENT",
    )

    assert len(result) == 768
    assert service.client.post.await_count == 2
    no_wait.assert_awaited_once_with(1.0)


@pytest.mark.asyncio
async def test_gemini_respects_retry_after_header(
    monkeypatch,
    no_wait,
):
    monkeypatch.setattr(
        settings,
        "GEMINI_EMBEDDING_MAX_RETRY_DELAY",
        3.0,
    )

    service = make_service()
    service.client.post.side_effect = [
        make_response(
            429,
            headers={"Retry-After": "20"},
        ),
        make_response(200, values=[0.1] * 768),
    ]

    await service._generate_gemini_embedding(
        "document",
        "RETRIEVAL_DOCUMENT",
    )

    no_wait.assert_awaited_once_with(3.0)


@pytest.mark.asyncio
async def test_gemini_retry_delay_uses_exponential_backoff():
    assert service_delay(0) == 1.0
    assert service_delay(1) == 2.0
    assert service_delay(2) == 4.0


def service_delay(attempt):
    return EmbeddingService._retry_delay(attempt)


@pytest.mark.asyncio
async def test_gemini_retry_exhaustion(no_wait):
    service = make_service()
    service.client.post.return_value = make_response(503)

    with pytest.raises(httpx.HTTPStatusError):
        await service._generate_gemini_embedding(
            "document",
            "RETRIEVAL_DOCUMENT",
        )

    assert service.client.post.await_count == (
        settings.GEMINI_EMBEDDING_MAX_RETRIES + 1
    )
    assert no_wait.await_count == settings.GEMINI_EMBEDDING_MAX_RETRIES


@pytest.mark.asyncio
async def test_gemini_authentication_failure_is_not_retried(no_wait):
    service = make_service()
    service.client.post.return_value = make_response(401)

    with pytest.raises(httpx.HTTPStatusError):
        await service._generate_gemini_embedding(
            "document",
            "RETRIEVAL_DOCUMENT",
        )

    service.client.post.assert_awaited_once()
    no_wait.assert_not_awaited()


@pytest.mark.asyncio
async def test_gemini_retries_network_timeout(no_wait):
    service = make_service()

    service.client.post.side_effect = [
        httpx.TimeoutException("temporary timeout"),
        make_response(200, values=[0.1] * 768),
    ]

    result = await service._generate_gemini_embedding(
        "document",
        "RETRIEVAL_DOCUMENT",
    )

    assert len(result) == 768
    assert service.client.post.await_count == 2
    no_wait.assert_awaited_once_with(1.0)


@pytest.mark.asyncio
async def test_gemini_rejects_zero_vector(monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_DIMENSION", 3)

    service = make_service()
    service.client.post.return_value = make_response(
        200,
        values=[0.0, 0.0, 0.0],
    )

    with pytest.raises(ValueError, match="must not be zero"):
        await service.embed_query("query")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "values",
    [
        [float("nan"), 0.1, 0.2],
        [float("inf"), 0.1, 0.2],
        [-float("inf"), 0.1, 0.2],
    ],
)
async def test_gemini_rejects_non_finite_values(
    monkeypatch,
    values,
):
    monkeypatch.setattr(settings, "EMBEDDING_DIMENSION", 3)

    service = make_service()
    service.client.post.return_value = make_response(
        200,
        values=values,
    )

    with pytest.raises(ValueError, match="must be finite"):
        await service.embed_query("query")


@pytest.mark.asyncio
async def test_gemini_rejects_non_numeric_values(monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_DIMENSION", 3)

    service = make_service()
    service.client.post.return_value = make_response(
        200,
        values=[0.1, "invalid", 0.3],
    )

    with pytest.raises(ValueError, match="must be numeric"):
        await service.embed_query("query")


@pytest.mark.asyncio
async def test_gemini_concurrency_respects_configured_limit(
    monkeypatch,
):
    monkeypatch.setattr(
        settings,
        "GEMINI_EMBEDDING_MAX_CONCURRENCY",
        2,
    )

    service = make_service()

    active = 0
    maximum_active = 0

    async def fake_generate(text, task_type):
        nonlocal active, maximum_active

        active += 1
        maximum_active = max(maximum_active, active)

        await asyncio.sleep(0)

        active -= 1
        return [0.1] * 768

    service._generate_gemini_embedding = fake_generate

    result = await service._generate_embeddings(
        ["one", "two", "three", "four", "five"],
        task_type="RETRIEVAL_DOCUMENT",
    )

    assert len(result) == 5
    assert maximum_active == 2


def test_retry_delay_is_capped(monkeypatch):
    monkeypatch.setattr(
        settings,
        "GEMINI_EMBEDDING_MAX_RETRY_DELAY",
        3.0,
    )

    assert EmbeddingService._retry_delay(5) == 3.0


def test_retry_after_invalid_value_uses_backoff(monkeypatch):
    monkeypatch.setattr(
        settings,
        "GEMINI_EMBEDDING_MAX_RETRY_DELAY",
        8.0,
    )

    assert EmbeddingService._retry_delay(
        1,
        retry_after="not-a-number",
    ) == 2.0


def test_gemini_retry_configuration_defaults():
    assert settings.GEMINI_EMBEDDING_MAX_RETRIES == 3
    assert settings.GEMINI_EMBEDDING_MAX_CONCURRENCY == 4
    assert settings.GEMINI_EMBEDDING_MAX_RETRY_DELAY == 8.0


def test_gemini_zero_retries_is_allowed():
    from backend.app.core.config import Settings

    config = Settings(
        _env_file=None,
        GEMINI_EMBEDDING_MAX_RETRIES=0,
    )

    assert config.GEMINI_EMBEDDING_MAX_RETRIES == 0


def test_gemini_negative_retries_are_rejected():
    from pydantic import ValidationError
    from backend.app.core.config import Settings

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            GEMINI_EMBEDDING_MAX_RETRIES=-1,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("GEMINI_EMBEDDING_MAX_CONCURRENCY", 0),
        ("GEMINI_EMBEDDING_MAX_RETRY_DELAY", 0),
    ],
)
def test_gemini_retry_settings_must_be_positive(field, value):
    from pydantic import ValidationError
    from backend.app.core.config import Settings

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            **{field: value},
        )
