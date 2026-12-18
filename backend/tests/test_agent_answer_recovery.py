import json

from unittest.mock import AsyncMock

import pytest

from pydantic import BaseModel

from backend.app.agents.agent import Agent

from backend.app.agents.models import (
    AgentLLMResponse,
    ToolCall,
)

from backend.app.agents.state import (
    AgentConfig,
    AgentStatus,
)

from backend.app.agents.tool_registry import ToolRegistry

from backend.app.agents.tools.base import BaseTool

from backend.app.agents.tools.calculator import (
    CalculatorTool,
)

import sys

from backend.app.agents.graph.graph_agent import GraphAgent


class MockRAGArguments(BaseModel):
    question: str


class MockRAGTool(BaseTool):

    name = "search_knowledge_base"

    description = "Retrieve test document evidence"

    args_schema = MockRAGArguments

    async def execute(self, question: str):

        return {
            "status": "answered",
            "question": question,
            "answer": "The entitlement is 30 days [abc:1].",
            "sources": [
                {
                    "citation_id": "abc:1",
                    "chunk_id": "chunk-1",
                    "source": "leave_policy.txt",
                    "content": "Annual leave is 30 days.",
                }
            ],
        }


def text_response(content):

    return AgentLLMResponse(
        content=content
    )


def rag_response():

    return AgentLLMResponse(
        tool_calls=[
            ToolCall(
                id="rag-call-1",
                name="search_knowledge_base",
                arguments=json.dumps({
                    "question": "Annual leave entitlement"
                }),
            )
        ]
    )


def calculator_response(
    call_id="calc-1",
    arguments=None,
):

    if arguments is None:

        arguments = {
            "operation": "multiply",
            "a": 7,
            "b": 8,
        }

    return AgentLLMResponse(
        tool_calls=[
            ToolCall(
                id=call_id,
                name="calculator",
                arguments=json.dumps(arguments),
            )
        ]
    )


def simulated_response():

    return text_response(
        json.dumps({
            "name": "calculator",
            "arguments": {
                "operation": "multiply",
                "a": 7,
                "b": 8,
            },
        })
    )

@pytest.fixture(
    autouse=True,
    params=[Agent, GraphAgent],
    ids=["custom", "langgraph"],
)
def agent_implementation(request, monkeypatch):

    monkeypatch.setattr(
        sys.modules[__name__],
        "Agent",
        request.param,
    )

def make_agent(
    responses,
    cumulative=5,
    consecutive=2,
    iterations=12,
):

    model = AsyncMock()

    model.generate_with_tools.side_effect = responses

    registry = ToolRegistry()

    registry.register(
        MockRAGTool()
    )

    registry.register(
        CalculatorTool()
    )

    agent = Agent(
        llm_service=model,
        registry=registry,
        config=AgentConfig(
            max_iterations=iterations,
            max_correction_retries=cumulative,
            max_consecutive_correction_retries=consecutive,
        ),
    )

    return agent, model


@pytest.mark.asyncio
async def test_valid_answer_first_attempt():

    agent, _ = make_agent([
        rag_response(),
        text_response(
            "The entitlement is 30 days [abc:1]."
        ),
    ])

    result = await agent.run(
        "What is the annual leave entitlement?"
    )

    assert result.success

    assert result.correction_retries == 0

    assert result.reliability.final_answer_attempts == 1

    assert result.reliability.first_pass_citation_valid is True

    assert result.reliability.final_citation_valid is True


@pytest.mark.asyncio
async def test_missing_citation_recovery():

    agent, _ = make_agent([
        rag_response(),
        text_response(
            "The entitlement is 30 days."
        ),
        text_response(
            "The entitlement is 30 days [abc:1]."
        ),
    ])

    result = await agent.run(
        "What is the annual leave entitlement?"
    )

    assert result.success

    assert result.iterations == 3

    assert result.correction_retries == 1

    assert result.reliability.final_answer_attempts == 2

    assert result.reliability.invalid_final_answer_failures == 1

    assert result.reliability.final_answer_correction_retries == 1

    assert result.reliability.first_pass_citation_valid is False

    assert result.reliability.final_citation_valid is True


@pytest.mark.asyncio
async def test_unknown_citation_recovery():

    agent, _ = make_agent([
        rag_response(),
        text_response(
            "The entitlement is 30 days [fake:1]."
        ),
        text_response(
            "The entitlement is 30 days [abc:1]."
        ),
    ])

    result = await agent.run(
        "What is the annual leave entitlement?"
    )

    assert result.success

    assert "[fake:1]" not in result.answer

    assert result.correction_retries == 1


@pytest.mark.asyncio
async def test_invalid_answer_exhaustion():

    agent, _ = make_agent([
        rag_response(),
        text_response("30 days."),
        text_response("30 days [fake:1]."),
        text_response("30 days [1]."),
    ])

    result = await agent.run(
        "What is the annual leave entitlement?"
    )

    assert not result.success

    assert result.status == AgentStatus.INVALID_RESPONSE

    assert result.answer is None

    assert result.correction_retries == 2

    assert result.reliability.invalid_final_answer_failures == 3

    assert result.reliability.final_answer_attempts == 3

    assert result.reliability.final_citation_valid is False

    assert (
        result.reliability.retry_exhaustion_reason
        == "consecutive_limit"
    )


@pytest.mark.asyncio
async def test_no_correction_budget():

    agent, _ = make_agent(
        [
            rag_response(),
            text_response("30 days."),
        ],
        cumulative=0,
    )

    result = await agent.run(
        "What is the annual leave entitlement?"
    )

    assert result.status == AgentStatus.INVALID_RESPONSE

    assert result.answer is None

    assert result.correction_retries == 0

    assert result.reliability.invalid_final_answer_failures == 1

    assert (
        result.reliability.retry_exhaustion_reason
        == "cumulative_limit"
    )


@pytest.mark.asyncio
async def test_iteration_budget_exhaustion():

    agent, _ = make_agent(
        [
            rag_response(),
            text_response("30 days."),
        ],
        iterations=2,
    )

    result = await agent.run(
        "What is the annual leave entitlement?"
    )

    assert result.status == AgentStatus.INVALID_RESPONSE

    assert result.answer is None

    assert (
        result.reliability.retry_exhaustion_reason
        == "iteration_limit"
    )


@pytest.mark.asyncio
async def test_simulated_tool_recovery():

    agent, _ = make_agent([
        simulated_response(),
        calculator_response(),
        text_response("The answer is 56."),
    ])

    result = await agent.run(
        "Calculate 7 multiplied by 8."
    )

    assert result.success

    assert result.correction_retries == 1

    assert result.reliability.simulated_tool_call_failures == 1

    assert result.reliability.tool_call_correction_retries == 1

    assert result.reliability.final_answer_correction_retries == 0


@pytest.mark.asyncio
async def test_shared_correction_budget():

    agent, _ = make_agent(
        [
            simulated_response(),
            text_response("An answer [fake:1]."),
            simulated_response(),
        ],
        cumulative=5,
        consecutive=2,
    )

    result = await agent.run(
        "Calculate 7 multiplied by 8."
    )

    assert result.status == AgentStatus.INVALID_RESPONSE

    assert result.correction_retries == 2

    assert result.reliability.simulated_tool_call_failures == 2

    assert result.reliability.invalid_final_answer_failures == 1

    assert result.reliability.tool_call_correction_retries == 1

    assert result.reliability.final_answer_correction_retries == 1


@pytest.mark.asyncio
async def test_successful_progress_resets_streak():

    agent, _ = make_agent(
        [
            simulated_response(),
            calculator_response(),
            simulated_response(),
            calculator_response(
                call_id="calc-2",
                arguments={
                    "operation": "add",
                    "a": 56,
                    "b": 10,
                },
            ),
            simulated_response(),
            text_response("The result is 66."),
        ],
        cumulative=5,
        consecutive=1,
    )

    result = await agent.run(
        "Multiply 7 by 8 and add 10."
    )

    assert result.success

    assert result.correction_retries == 3

    assert result.reliability.peak_consecutive_retries == 1


@pytest.mark.asyncio
async def test_duplicate_tool_call_does_not_reset_streak():

    agent, _ = make_agent(
        [
            calculator_response(),
            simulated_response(),
            calculator_response(
                call_id="calc-2",
                arguments={
                    "b": 8,
                    "a": 7,
                    "operation": "multiply",
                },
            ),
            simulated_response(),
        ],
        consecutive=1,
    )

    result = await agent.run(
        "Calculate 7 multiplied by 8."
    )

    assert result.status == AgentStatus.INVALID_RESPONSE

    assert result.correction_retries == 1

    assert (
        result.reliability.retry_exhaustion_reason
        == "consecutive_limit"
    )


@pytest.mark.asyncio
async def test_failed_tool_does_not_reset_streak():

    agent, _ = make_agent(
        [
            simulated_response(),
            calculator_response(
                arguments={
                    "operation": "divide",
                    "a": 100,
                    "b": 0,
                }
            ),
            simulated_response(),
        ],
        consecutive=1,
    )

    result = await agent.run(
        "Calculate 100 divided by zero."
    )

    assert result.status == AgentStatus.INVALID_RESPONSE

    assert result.traces[0].tool_result.success is False

    assert result.correction_retries == 1


@pytest.mark.asyncio
async def test_cumulative_limit_after_progress():

    agent, _ = make_agent(
        [
            simulated_response(),
            calculator_response(),
            simulated_response(),
        ],
        cumulative=1,
        consecutive=2,
    )

    result = await agent.run(
        "Calculate 7 multiplied by 8."
    )

    assert result.status == AgentStatus.INVALID_RESPONSE

    assert (
        result.reliability.retry_exhaustion_reason
        == "cumulative_limit"
    )


@pytest.mark.asyncio
async def test_conversation_requires_no_citations():

    agent, _ = make_agent([
        text_response("Hello! How can I help?")
    ])

    result = await agent.run("Hello")

    assert result.success

    assert result.total_tool_calls == 0

    assert result.reliability.final_answer_attempts == 1

    assert result.reliability.first_pass_citation_valid is None

    assert result.reliability.final_citation_valid is None


@pytest.mark.asyncio
async def test_historical_citation_rejected():

    agent, _ = make_agent([
        text_response(
            "The previous policy states 30 days [old:1]."
        ),
        text_response(
            "I need fresh evidence to verify that policy."
        ),
    ])

    result = await agent.run(
        question="What about that policy?",
        history=[
            {
                "role": "user",
                "content": "What is the leave policy?",
            },
            {
                "role": "assistant",
                "content": "30 days [old:1].",
            },
        ],
    )

    assert result.success

    assert result.correction_retries == 1

    assert "[old:1]" not in result.answer


@pytest.mark.asyncio
async def test_reliability_state_isolation():

    agent, _ = make_agent([
        simulated_response(),
        calculator_response(),
        text_response("The answer is 56."),
        text_response("Hello!"),
    ])

    first = await agent.run(
        "Calculate 7 multiplied by 8."
    )

    second = await agent.run("Hello")

    assert first.correction_retries == 1

    assert second.correction_retries == 0

    assert second.reliability.simulated_tool_call_failures == 0

    assert second.reliability.peak_consecutive_retries == 0


@pytest.mark.asyncio
async def test_legacy_citation_recovery():

    agent, _ = make_agent([
        rag_response(),
        text_response("30 days [1]."),
        text_response("30 days [abc:1]."),
    ])

    result = await agent.run(
        "What is the annual leave entitlement?"
    )

    assert result.success

    assert result.correction_retries == 1

    assert result.reliability.final_citation_valid is True