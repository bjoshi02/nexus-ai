import asyncio

from unittest.mock import AsyncMock

from backend.app.services.query_transformer import (
    QueryTransformer,
)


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