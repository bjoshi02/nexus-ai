import asyncio

from unittest.mock import AsyncMock

from backend.app.services.query_transformer import (
    QueryTransformer,
)

import pytest


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        '{"query": "Annual leave policy"}',
        '```json\n{"query": "Annual leave policy"}\n```',
        '```\n{"query": "Annual leave policy"}\n```',
    ],
)
async def test_rewrite_json_formats(response):

    llm = AsyncMock()

    llm.generate_response.return_value = response

    transformer = QueryTransformer(llm)

    result = await transformer.rewrite(
        "How many leaves?"
    )

    assert result == "Annual leave policy"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        "",
        "Invalid JSON",
        '{"query":',
        '{"query": ""}',
        '{"query": 123}',
        '{"invalid": "value"}',
        '["Invalid structure"]',
    ],
)
async def test_rewrite_invalid_response(response):

    llm = AsyncMock()

    llm.generate_response.return_value = response

    transformer = QueryTransformer(llm)

    original_query = "How many leaves?"

    result = await transformer.rewrite(
        original_query
    )

    assert result == original_query


@pytest.mark.asyncio
async def test_expand_markdown_json():

    llm = AsyncMock()

    llm.generate_response.return_value = (
        '```json\n'
        '["Annual leave policy", "Paid leave entitlement"]'
        '\n```'
    )

    transformer = QueryTransformer(llm)

    result = await transformer.expand(
        "How many leaves?"
    )

    assert result == [
        "How many leaves?",
        "Annual leave policy",
        "Paid leave entitlement",
    ]


@pytest.mark.asyncio
async def test_expand_invalid_response():

    llm = AsyncMock()

    llm.generate_response.return_value = (
        "Invalid JSON"
    )

    transformer = QueryTransformer(llm)

    result = await transformer.expand(
        "How many leaves?"
    )

    assert result == ["How many leaves?"]


def test_query_rewriting():

    llm_service = AsyncMock()

    llm_service.generate_response.return_value = (
        '{"query": "What is the employee work-from-home policy?"}'
    )

    transformer = QueryTransformer(llm_service)

    result = asyncio.run(
        transformer.rewrite("can i wfh?")
    )

    assert result == (
        "What is the employee work-from-home policy?"
    )

    llm_service.generate_response.assert_awaited_once()


def test_rewrite_empty_response():

    llm_service = AsyncMock()

    llm_service.generate_response.return_value = None

    transformer = QueryTransformer(llm_service)

    result = asyncio.run(
        transformer.rewrite("Employee leave policy")
    )

    assert result == "Employee leave policy"


def test_rewrite_llm_failure():

    llm_service = AsyncMock()

    llm_service.generate_response.side_effect = (
        RuntimeError("LLM unavailable")
    )

    transformer = QueryTransformer(llm_service)

    result = asyncio.run(
        transformer.rewrite("Employee leave policy")
    )

    assert result == "Employee leave policy"


def test_rewrite_empty_query():

    llm_service = AsyncMock()

    transformer = QueryTransformer(llm_service)

    result = asyncio.run(
        transformer.rewrite("   ")
    )

    assert result == ""

    llm_service.generate_response.assert_not_awaited()


def test_query_expansion():

    llm_service = AsyncMock()

    llm_service.generate_response.return_value = """
    [
        "Work from home policy",
        "Remote working rules",
        "Employee telecommuting policy"
    ]
    """

    transformer = QueryTransformer(llm_service)

    result = asyncio.run(
        transformer.expand("WFH policy")
    )

    assert result == [
        "WFH policy",
        "Work from home policy",
        "Remote working rules",
        "Employee telecommuting policy",
    ]


def test_expansion_invalid_json():

    llm_service = AsyncMock()

    llm_service.generate_response.return_value = (
        "Invalid JSON response"
    )

    transformer = QueryTransformer(llm_service)

    result = asyncio.run(
        transformer.expand("WFH policy")
    )

    assert result == ["WFH policy"]


def test_expansion_removes_duplicates():

    llm_service = AsyncMock()

    llm_service.generate_response.return_value = """
    [
        "WFH policy",
        "Remote work policy",
        "remote work policy",
        ""
    ]
    """

    transformer = QueryTransformer(llm_service)

    result = asyncio.run(
        transformer.expand("WFH policy")
    )

    assert result == [
        "WFH policy",
        "Remote work policy",
    ]

def test_rewrite_invalid_json():

    llm_service = AsyncMock()

    llm_service.generate_response.return_value = (
        'Rewritten Query: "Remote work policy"'
    )

    transformer = QueryTransformer(llm_service)

    result = asyncio.run(
        transformer.rewrite("WFH policy")
    )

    assert result == "WFH policy"


def test_rewrite_missing_query_field():

    llm_service = AsyncMock()

    llm_service.generate_response.return_value = (
        '{"answer": "Remote work policy"}'
    )

    transformer = QueryTransformer(llm_service)

    result = asyncio.run(
        transformer.rewrite("WFH policy")
    )

    assert result == "WFH policy"


def test_rewrite_invalid_query_type():

    llm_service = AsyncMock()

    llm_service.generate_response.return_value = (
        '{"query": 123}'
    )

    transformer = QueryTransformer(llm_service)

    result = asyncio.run(
        transformer.rewrite("WFH policy")
    )

    assert result == "WFH policy"