import json

from unittest.mock import AsyncMock

import pytest

from backend.app.agents.models import ToolCall

from backend.app.agents.tool_executor import ToolExecutor

from backend.app.agents.tool_registry import ToolRegistry

from backend.app.agents.tools.rag_tool import RAGTool

from backend.app.models.rag import (
    RAGQueryResponse,
    SourceReference,
)


INSUFFICIENT_CONTEXT = (
    "The knowledge base does not contain "
    "sufficient relevant information to "
    "answer this question."
)


@pytest.fixture
def pipeline():

    pipeline = AsyncMock()

    pipeline.INSUFFICIENT_CONTEXT_ANSWER = (
        INSUFFICIENT_CONTEXT
    )

    pipeline.query.return_value = RAGQueryResponse(
        question="How many annual leaves?",
        answer="Employees receive 24 annual leaves [1].",
        sources=[
            SourceReference(
                reference_id=1,
                chunk_id="chunk-1",
                source="leave_policy.pdf",
                page_number=1,
                content=(
                    "Employees receive 24 annual leaves."
                ),
            )
        ],
        model="test-model",
        provider="test-provider",
    )

    return pipeline


@pytest.mark.asyncio
async def test_rag_tool_success(pipeline):

    tool = RAGTool(pipeline)

    result = await tool.execute(
        question="How many annual leaves?"
    )

    assert result["status"] == "answered"

    assert len(result["sources"]) == 1

    citation_id = (
        result["sources"][0]["citation_id"]
    )

    assert f"[{citation_id}]" in result["answer"]

    assert "[1]" not in result["answer"]

    assert result["sources"][0]["source"] == (
        "leave_policy.pdf"
    )

    pipeline.query.assert_awaited_once_with(
        question="How many annual leaves?",
        source=None,
    )


@pytest.mark.asyncio
async def test_rag_tool_source_filter(pipeline):

    tool = RAGTool(pipeline)

    await tool.execute(
        question="Annual leave entitlement?",
        source="leave_policy.pdf",
    )

    pipeline.query.assert_awaited_once_with(
        question="Annual leave entitlement?",
        source="leave_policy.pdf",
    )


@pytest.mark.asyncio
async def test_unique_citation_namespaces(pipeline):

    tool = RAGTool(pipeline)

    first = await tool.execute(
        question="Question one"
    )

    second = await tool.execute(
        question="Question two"
    )

    first_id = first["sources"][0]["citation_id"]

    second_id = second["sources"][0]["citation_id"]

    assert first_id != second_id


@pytest.mark.asyncio
async def test_insufficient_context(pipeline):

    pipeline.query.return_value = RAGQueryResponse(
        question="Unknown question",
        answer=INSUFFICIENT_CONTEXT,
        sources=[],
        model="test-model",
        provider="test-provider",
    )

    result = await RAGTool(pipeline).execute(
        question="Unknown question"
    )

    assert result["status"] == "insufficient_context"

    assert result["sources"] == []


@pytest.mark.asyncio
async def test_abstention_with_retrieved_sources(pipeline):

    pipeline.query.return_value.answer = (
        INSUFFICIENT_CONTEXT
    )

    result = await RAGTool(pipeline).execute(
        question="Unknown question"
    )

    assert result["status"] == "insufficient_context"

    assert result["sources"] == []


@pytest.mark.asyncio
async def test_unknown_citation_rejected(pipeline):

    pipeline.query.return_value.answer = (
        "Employees receive 24 annual leaves [99]."
    )

    with pytest.raises(
        ValueError,
        match="unknown citation",
    ):

        await RAGTool(pipeline).execute(
            question="Annual leave entitlement?"
        )


@pytest.mark.asyncio
async def test_pipeline_failure_handled(pipeline):

    pipeline.query.side_effect = RuntimeError(
        "Database unavailable"
    )

    registry = ToolRegistry()

    registry.register(
        RAGTool(pipeline)
    )

    executor = ToolExecutor(registry)

    result = await executor.execute(
        ToolCall(
            id="call_1",
            name="search_knowledge_base",
            arguments=json.dumps({
                "question": "Annual leave entitlement?"
            }),
        )
    )

    assert not result.success

    assert result.error is not None


@pytest.mark.asyncio
async def test_empty_question_rejected(pipeline):

    registry = ToolRegistry()

    registry.register(
        RAGTool(pipeline)
    )

    executor = ToolExecutor(registry)

    result = await executor.execute(
        ToolCall(
            id="call_1",
            name="search_knowledge_base",
            arguments=json.dumps({
                "question": "   "
            }),
        )
    )

    assert not result.success

    pipeline.query.assert_not_awaited()


def test_rag_tool_schema(pipeline):

    schema = RAGTool(pipeline).get_schema()

    assert schema["type"] == "function"

    assert schema["function"]["name"] == (
        "search_knowledge_base"
    )

    parameters = schema["function"]["parameters"]

    assert "question" in parameters["required"]

    assert "source" in parameters["properties"]

@pytest.mark.asyncio
async def test_rag_tool_preserves_failure_code(pipeline):
    from backend.app.models.rag import RAGFailureCode

    pipeline.query.return_value.failure_code = (
        RAGFailureCode.INVALID_CITATIONS
    )

    result = await RAGTool(pipeline).execute(
        question="Annual leave entitlement?"
    )

    assert result["status"] == "insufficient_context"
    assert result["failure_code"] == "invalid_citations"
    assert result["sources"] == []