import json

import re

from unittest.mock import AsyncMock

import pytest

from backend.app.agents.agent_factory import create_agent

from backend.app.agents.models import (
    AgentLLMResponse,
    ToolCall,
)

from backend.app.api.agent import (
    build_agent_response,
    validate_agent_citations,
)

from backend.app.models.agent import (
    AgentSourceReference,
)

from backend.app.models.rag import (
    RAGQueryResponse,
    SourceReference,
)


@pytest.fixture
def pipeline():
    pipeline = AsyncMock()

    pipeline.INSUFFICIENT_CONTEXT_ANSWER = (
        "The knowledge base does not contain "
        "sufficient relevant information to "
        "answer this question."
    )

    pipeline.query.return_value = RAGQueryResponse(
        question="Compare annual leave policies",
        answer=(
            "The 2026 entitlement is 24 days [1]. "
            "The 2027 entitlement is 30 days [2]."
        ),
        sources=[
            SourceReference(
                reference_id=1,
                chunk_id="chunk-2026",
                source="leave_policy_2026.pdf",
                content=(
                    "This policy is effective in 2026. "
                    "Annual leave entitlement is 24 days."
                ),
            ),
            SourceReference(
                reference_id=2,
                chunk_id="chunk-2027",
                source="leave_policy_2027.pdf",
                content=(
                    "This policy is effective in 2027. "
                    "Annual leave entitlement is 30 days."
                ),
            ),
        ],
        model="test-model",
        provider="test-provider",
    )

    return pipeline


def make_tool_response(
    name,
    arguments,
    call_id,
):

    return AgentLLMResponse(
        tool_calls=[
            ToolCall(
                id=call_id,
                name=name,
                arguments=json.dumps(arguments),
            )
        ],
        finish_reason="tool_calls",
    )


def make_final_response(content):

    return AgentLLMResponse(
        content=content,
        finish_reason="stop",
    )


@pytest.mark.asyncio
async def test_direct_answer_without_retrieval(pipeline):

    llm = AsyncMock()

    llm.generate_with_tools.return_value = (
        make_final_response(
            "Hello! How can I help you?"
        )
    )

    agent = create_agent(
        pipeline=pipeline,
        model_service=llm,
    )

    result = await agent.run("Hello!")

    assert result.success

    assert result.total_tool_calls == 0

    assert result.iterations == 1

    pipeline.query.assert_not_awaited()


@pytest.mark.asyncio
async def test_calculator_without_retrieval(pipeline):

    llm = AsyncMock()

    llm.generate_with_tools.side_effect = [

        make_tool_response(
            "calculator",
            {
                "operation": "multiply",
                "a": 12,
                "b": 8,
            },
            "call-1",
        ),

        make_final_response(
            "The answer is 96."
        ),
    ]

    agent = create_agent(
        pipeline=pipeline,
        model_service=llm,
    )

    result = await agent.run(
        "Calculate 12 multiplied by 8"
    )

    assert result.success

    assert result.total_tool_calls == 1

    assert result.traces[0].tool_result.output[
        "result"
    ] == 96

    pipeline.query.assert_not_awaited()


@pytest.mark.asyncio
async def test_document_retrieval(pipeline):

    llm = AsyncMock()

    async def generate(**kwargs):

        observations = [
            json.loads(message["content"])
            for message in kwargs["messages"]
            if message["role"] == "tool"
        ]

        if not observations:

            return make_tool_response(
                "search_knowledge_base",
                {
                    "question": (
                        "Compare annual leave policies "
                        "for 2026 and 2027"
                    )
                },
                "call-1",
            )

        return make_final_response(
            observations[-1]["output"]["answer"]
        )

    llm.generate_with_tools.side_effect = generate

    agent = create_agent(
        pipeline=pipeline,
        model_service=llm,
    )

    result = await agent.run(
        "Compare annual leave policies"
    )

    assert result.success

    assert result.total_tool_calls == 1

    response = build_agent_response(
        result,
        model="test-model",
        provider="test-provider",
    )

    assert response.citation_valid is True

    assert len(response.sources) == 2


@pytest.mark.asyncio
async def test_rag_calculator_dependency(pipeline):
    llm = AsyncMock()

    async def generate(**kwargs):
        observations = [
            json.loads(message["content"])
            for message in kwargs["messages"]
            if message["role"] == "tool"
        ]

        if len(observations) == 0:
            return make_tool_response(
                "search_knowledge_base",
                {
                    "question": (
                        "Annual leave entitlements "
                        "for 2026 and 2027"
                    )
                },
                "call-1",
            )

        rag_output = observations[0]["output"]

        if len(observations) == 1:
            first_match = re.search(
                r"(\d+)\s+days",
                rag_output["sources"][0]["content"],
            )

            second_match = re.search(
                r"(\d+)\s+days",
                rag_output["sources"][1]["content"],
            )

            assert first_match is not None
            assert second_match is not None

            first_value = int(first_match.group(1))
            second_value = int(second_match.group(1))

            return make_tool_response(
                "calculator",
                {
                    "operation": "percentage_change",
                    "a": first_value,
                    "b": second_value,
                },
                "call-2",
            )

        calculator_output = observations[1]["output"]

        assert calculator_output is not None, (
            f"Calculator execution failed: {observations[1]}"
        )

        percentage = calculator_output["result"]

        first_id = (
            rag_output["sources"][0]["citation_id"]
        )

        second_id = (
            rag_output["sources"][1]["citation_id"]
        )

        return make_final_response(
            f"Annual leave increased from "
            f"24 days [{first_id}] to "
            f"30 days [{second_id}], "
            f"an increase of {percentage}%."
        )

    llm.generate_with_tools.side_effect = generate

    agent = create_agent(
        pipeline=pipeline,
        model_service=llm,
    )

    result = await agent.run(
        "Calculate the percentage increase in "
        "annual leaves from 2026 to 2027"
    )

    assert result.success
    assert result.iterations == 3
    assert result.total_tool_calls == 2

    assert [
        trace.tool_call.name
        for trace in result.traces
    ] == [
        "search_knowledge_base",
        "calculator",
    ]

    assert [
        trace.iteration
        for trace in result.traces
    ] == [1, 2]

    assert result.traces[1].tool_result.output[
        "result"
    ] == pytest.approx(25)

    response = build_agent_response(
        result,
        model="test-model",
        provider="test-provider",
    )

    assert response.citation_valid is True
    assert len(response.sources) == 2
    assert "25.0%" in response.answer


@pytest.mark.asyncio
async def test_insufficient_context_no_calculation(
    pipeline,
):

    pipeline.query.return_value = RAGQueryResponse(
        question="Unknown policy",
        answer=pipeline.INSUFFICIENT_CONTEXT_ANSWER,
        sources=[],
        model="test-model",
        provider="test-provider",
    )

    llm = AsyncMock()

    llm.generate_with_tools.side_effect = [

        make_tool_response(
            "search_knowledge_base",
            {
                "question": "Unknown policy"
            },
            "call-1",
        ),

        make_final_response(
            "There is insufficient information "
            "to calculate the percentage increase."
        ),
    ]

    agent = create_agent(
        pipeline=pipeline,
        model_service=llm,
    )

    result = await agent.run(
        "Calculate the increase in an unknown policy"
    )

    assert result.success

    assert result.total_tool_calls == 1

    assert result.traces[0].tool_result.output[
        "status"
    ] == "insufficient_context"


@pytest.fixture
def sources():

    return [
        AgentSourceReference(
            citation_id="abc123:1",
            chunk_id="chunk-1",
            source="policy.pdf",
            content="Annual leave: 24 days.",
        )
    ]


def test_valid_citation(sources):

    assert validate_agent_citations(
        "Annual leave is 24 days [abc123:1].",
        sources,
    ) is True


def test_unknown_citation(sources):

    assert validate_agent_citations(
        "Annual leave is 24 days [xyz123:1].",
        sources,
    ) is False


def test_missing_citation(sources):

    assert validate_agent_citations(
        "Annual leave is 24 days.",
        sources,
    ) is False


def test_legacy_citation_rejected(sources):

    assert validate_agent_citations(
        "Annual leave is 24 days [1].",
        sources,
    ) is False


def test_no_citation_required():

    assert validate_agent_citations(
        "Hello! How can I help?",
        [],
    ) is None


def test_invented_citation_without_retrieval():

    assert validate_agent_citations(
        "The policy states 24 days [abc123:1].",
        [],
    ) is False