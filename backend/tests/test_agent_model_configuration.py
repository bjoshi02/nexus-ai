
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.app.core.config import settings
from backend.app.services.llm_service import (
    LLMService,
    llm_service,
    agent_llm_service,
)


def test_default_model_configuration():
    service = LLMService()

    expected_model = (
        settings.OLLAMA_MODEL
        if settings.LLM_PROVIDER == "ollama"
        else settings.OPENAI_MODEL
    )

    assert service.model == expected_model
    assert service.max_tokens == settings.LLM_MAX_TOKENS
    assert service.timeout == settings.LLM_TIMEOUT


def test_custom_model_configuration():
    service = LLMService(
        model="custom-model",
        max_tokens=4096,
        timeout=180,
    )

    assert service.model == "custom-model"
    assert service.max_tokens == 4096
    assert service.timeout == 180


def test_agent_model_configuration():
    expected_model = (
        settings.AGENT_OLLAMA_MODEL
        if settings.LLM_PROVIDER == "ollama"
        else settings.AGENT_OPENAI_MODEL
    )

    assert agent_llm_service.model == expected_model

    assert (
        agent_llm_service.max_tokens
        == settings.AGENT_LLM_MAX_TOKENS
    )

    assert (
        agent_llm_service.timeout
        == settings.AGENT_LLM_TIMEOUT
    )


def test_model_instances_are_independent():
    assert llm_service is not agent_llm_service

    assert (
        llm_service.client
        is not agent_llm_service.client
    )


def mock_completion():
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(
                    content="Test response",
                    tool_calls=[],
                ),
            )
        ]
    )


@pytest.mark.asyncio
async def test_generation_uses_instance_configuration(
    monkeypatch,
):
    service = LLMService(
        model="custom-model",
        max_tokens=4096,
    )

    create = AsyncMock(
        return_value=mock_completion()
    )

    monkeypatch.setattr(
        service.client.chat.completions,
        "create",
        create,
    )

    result = await service.generate_response(
        prompt="Hello"
    )

    assert result == "Test response"

    request = create.call_args.kwargs

    assert request["model"] == "custom-model"
    assert request["max_tokens"] == 4096


@pytest.mark.asyncio
async def test_agent_generation_uses_instance_budget(
    monkeypatch,
):
    service = LLMService(
        model="custom-agent",
        max_tokens=4096,
    )

    create = AsyncMock(
        return_value=mock_completion()
    )

    monkeypatch.setattr(
        service.client.chat.completions,
        "create",
        create,
    )

    result = await service.generate_with_tools(
        messages=[
            {
                "role": "user",
                "content": "Hello",
            }
        ],
        tools=[],
    )

    assert result.content == "Test response"

    request = create.call_args.kwargs

    assert request["model"] == "custom-agent"
    assert request["max_tokens"] == 4096


@pytest.mark.asyncio
async def test_explicit_token_budget_overrides_default(
    monkeypatch,
):
    service = LLMService(
        max_tokens=4096,
    )

    create = AsyncMock(
        return_value=mock_completion()
    )

    monkeypatch.setattr(
        service.client.chat.completions,
        "create",
        create,
    )

    await service.generate_response(
        prompt="Hello",
        max_tokens=128,
    )

    assert (
        create.call_args.kwargs["max_tokens"]
        == 128
    )
