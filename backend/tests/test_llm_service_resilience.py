
from types import SimpleNamespace

import httpx
from unittest.mock import AsyncMock

import pytest
from openai import APIConnectionError, APIStatusError

from backend.app.services.llm_service import LLMService


@pytest.fixture
def service():
    instance = LLMService.__new__(LLMService)
    instance.provider = "gemini"
    instance.model = "gemini-test"
    instance.max_tokens = 1024
    instance.timeout = 60.0
    instance.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=AsyncMock()
            )
        )
    )
    return instance


def completion(content="Answer", finish_reason="stop"):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content,
                    tool_calls=None,
                ),
                finish_reason=finish_reason,
            )
        ]
    )


def status_error(status_code, headers=None):
    request = httpx.Request(
        "POST",
        "https://example.test",
    )
    response = httpx.Response(
        status_code,
        request=request,
        headers=headers or {},
    )
    return APIStatusError(
        "Provider error",
        response=response,
        body=None,
    )


@pytest.mark.asyncio
async def test_gemini_retries_transient_503(
    service, monkeypatch
):
    create = service.client.chat.completions.create
    create.side_effect = [
        status_error(503),
        completion(),
    ]

    sleep = AsyncMock()
    monkeypatch.setattr(
        "backend.app.services.llm_service.asyncio.sleep",
        sleep,
    )

    result = await service.generate_response("Question")

    assert result == "Answer"
    assert create.await_count == 2
    sleep.assert_awaited_once_with(0.5)


@pytest.mark.asyncio
async def test_gemini_retries_rate_limit(
    service, monkeypatch
):
    create = service.client.chat.completions.create
    create.side_effect = [
        status_error(429, {"retry-after": "2"}),
        completion(),
    ]

    sleep = AsyncMock()
    monkeypatch.setattr(
        "backend.app.services.llm_service.asyncio.sleep",
        sleep,
    )

    await service.generate_response("Question")

    sleep.assert_awaited_once_with(2.0)


@pytest.mark.asyncio
async def test_gemini_retry_after_is_bounded(
    service, monkeypatch
):
    create = service.client.chat.completions.create
    create.side_effect = [
        status_error(429, {"retry-after": "100"}),
        completion(),
    ]

    sleep = AsyncMock()
    monkeypatch.setattr(
        "backend.app.services.llm_service.asyncio.sleep",
        sleep,
    )

    await service.generate_response("Question")

    sleep.assert_awaited_once_with(
        service.GEMINI_RETRY_MAX_DELAY
    )


@pytest.mark.asyncio
async def test_gemini_retries_connection_error(
    service, monkeypatch
):
    create = service.client.chat.completions.create
    create.side_effect = [
        APIConnectionError(request=httpx.Request("POST", "https://example.test")),
        completion(),
    ]

    sleep = AsyncMock()
    monkeypatch.setattr(
        "backend.app.services.llm_service.asyncio.sleep",
        sleep,
    )

    result = await service.generate_response("Question")

    assert result == "Answer"
    assert create.await_count == 2


@pytest.mark.asyncio
async def test_gemini_retry_exhaustion(
    service, monkeypatch
):
    create = service.client.chat.completions.create
    create.side_effect = status_error(503)

    sleep = AsyncMock()
    monkeypatch.setattr(
        "backend.app.services.llm_service.asyncio.sleep",
        sleep,
    )

    with pytest.raises(APIStatusError):
        await service.generate_response("Question")

    assert create.await_count == (
        service.GEMINI_MAX_RETRIES + 1
    )


@pytest.mark.asyncio
async def test_gemini_does_not_retry_authentication_error(
    service, monkeypatch
):
    create = service.client.chat.completions.create
    create.side_effect = status_error(401)

    sleep = AsyncMock()
    monkeypatch.setattr(
        "backend.app.services.llm_service.asyncio.sleep",
        sleep,
    )

    with pytest.raises(APIStatusError):
        await service.generate_response("Question")

    create.assert_awaited_once()
    sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_non_gemini_provider_does_not_retry(
    service, monkeypatch
):
    service.provider = "ollama"

    create = service.client.chat.completions.create
    create.side_effect = status_error(503)

    sleep = AsyncMock()
    monkeypatch.setattr(
        "backend.app.services.llm_service.asyncio.sleep",
        sleep,
    )

    with pytest.raises(APIStatusError):
        await service.generate_response("Question")

    create.assert_awaited_once()
    sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_normal_generation_rejects_content_filter(
    service,
):
    service.client.chat.completions.create.return_value = (
        completion(
            content="Filtered response",
            finish_reason="content_filter",
        )
    )

    with pytest.raises(RuntimeError, match="filtered"):
        await service.generate_response("Question")


@pytest.mark.asyncio
async def test_tool_generation_uses_retry_policy(
    service, monkeypatch
):
    create = service.client.chat.completions.create
    create.side_effect = [
        status_error(503),
        completion(),
    ]

    sleep = AsyncMock()
    monkeypatch.setattr(
        "backend.app.services.llm_service.asyncio.sleep",
        sleep,
    )

    result = await service.generate_with_tools(
        messages=[{"role": "user", "content": "Hello"}],
        tools=[],
    )

    assert result.content == "Answer"
    assert create.await_count == 2
