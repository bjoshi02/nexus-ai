from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.app.services.llm_service import (
    LLMService,
)


@pytest.fixture
def service():
    service = LLMService.__new__(LLMService)

    service.provider = "ollama"
    service.model = "test-model"
    service.max_tokens = 1024
    service.timeout = 60.0
    service.client = AsyncMock()

    return service


def completion(
    content,
    finish_reason="stop",
):

    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content
                ),
                finish_reason=finish_reason,
            )
        ]
    )


@pytest.mark.asyncio
async def test_normal_generation(service):

    create = service.client.chat.completions.create

    create.return_value = completion(
        "Normal answer"
    )

    result = await service.generate_response(
        prompt="Question"
    )

    assert result == "Normal answer"

    assert (
        "response_format"
        not in create.call_args.kwargs
    )


@pytest.mark.asyncio
async def test_structured_generation(service):

    create = service.client.chat.completions.create

    create.return_value = completion(
        '{"query": "Leave policy"}'
    )

    response_format = {
        "type": "json_object"
    }

    result = await service.generate_response(
        prompt="Rewrite query",
        response_format=response_format,
    )

    assert result == '{"query": "Leave policy"}'

    assert (
        create.call_args.kwargs["response_format"]
        == response_format
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    [None, "", "   "],
)
async def test_empty_response(service, content):

    create = service.client.chat.completions.create

    create.return_value = completion(content)

    with pytest.raises(
        RuntimeError,
        match="empty content",
    ):

        await service.generate_response(
            prompt="Question"
        )


@pytest.mark.asyncio
async def test_truncated_response(service):

    create = service.client.chat.completions.create

    create.return_value = completion(
        '{"query":',
        finish_reason="length",
    )

    with pytest.raises(
        RuntimeError,
        match="truncated",
    ):

        await service.generate_response(
            prompt="Question"
        )


@pytest.mark.asyncio
async def test_no_choices(service):

    create = service.client.chat.completions.create

    create.return_value = SimpleNamespace(
        choices=[]
    )

    with pytest.raises(
        RuntimeError,
        match="no completion choices",
    ):

        await service.generate_response(
            prompt="Question"
        )