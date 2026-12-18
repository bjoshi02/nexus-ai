import json
from unittest.mock import AsyncMock

import pytest

from backend.app.agents.agent import Agent
from backend.app.agents.graph.graph_agent import GraphAgent
from backend.app.agents.models import (
    AgentLLMResponse,
    ToolCall,
)
from backend.app.agents.state import (
    AgentConfig,
    AgentStatus,
)
from backend.app.agents.tool_registry import ToolRegistry
from backend.app.agents.tools.calculator import CalculatorTool


@pytest.fixture(
    params=[Agent, GraphAgent],
    ids=["custom", "langgraph"],
)
def agent_class(request):

    return request.param


def text_response(content):

    return AgentLLMResponse(
        content=content
    )


def calculator_response(
    operation="multiply",
    a=7,
    b=8,
    call_id="calc-1",
):

    return AgentLLMResponse(
        tool_calls=[
            ToolCall(
                id=call_id,
                name="calculator",
                arguments=json.dumps({
                    "operation": operation,
                    "a": a,
                    "b": b,
                }),
            )
        ]
    )


def make_agent(
    agent_class,
    responses,
    retries=2,
):

    llm = AsyncMock()

    llm.generate_with_tools.side_effect = responses

    registry = ToolRegistry()

    registry.register(
        CalculatorTool()
    )

    agent = agent_class(
        llm_service=llm,
        registry=registry,
        config=AgentConfig(
            max_iterations=8,
            max_correction_retries=retries,
            max_consecutive_correction_retries=2,
        ),
    )

    return agent, llm


@pytest.mark.asyncio
async def test_missing_calculator_recovered(
    agent_class,
):

    agent, llm = make_agent(
        agent_class,
        [
            text_response(
                "Using the calculator, the answer is 56."
            ),
            calculator_response(),
            text_response(
                "The result is 56."
            ),
        ],
    )

    result = await agent.run(
        "Use the calculator to multiply 7 by 8."
    )

    assert result.success

    assert result.total_tool_calls == 1

    assert result.iterations == 3

    assert result.correction_retries == 1

    assert (
        result.reliability.tool_execution_contract_failures
        == 1
    )

    assert (
        result.reliability.first_pass_tool_contract_valid
        is False
    )

    assert (
        result.reliability.final_tool_contract_valid
        is True
    )


@pytest.mark.asyncio
async def test_valid_execution_first_attempt(
    agent_class,
):

    agent, _ = make_agent(
        agent_class,
        [
            calculator_response(),
            text_response("The result is 56."),
        ],
    )

    result = await agent.run(
        "Use the calculator to multiply 7 by 8."
    )

    assert result.success

    assert result.correction_retries == 0

    assert (
        result.reliability.first_pass_tool_contract_valid
        is True
    )


@pytest.mark.asyncio
async def test_missing_tool_retry_exhaustion(
    agent_class,
):

    agent, _ = make_agent(
        agent_class,
        [
            text_response("The result is 56."),
            text_response("The result is 56."),
            text_response("The result is 56."),
        ],
    )

    result = await agent.run(
        "Use the calculator to multiply 7 by 8."
    )

    assert not result.success

    assert result.status == AgentStatus.INVALID_RESPONSE

    assert result.answer is None

    assert result.correction_retries == 2

    assert (
        result.reliability.tool_execution_contract_failures
        == 3
    )


@pytest.mark.asyncio
async def test_wrong_operation_recovered(
    agent_class,
):

    agent, _ = make_agent(
        agent_class,
        [
            calculator_response(
                operation="add",
                a=24,
                b=30,
            ),
            text_response("The increase is 25%."),
            calculator_response(
                operation="percentage_change",
                a=24,
                b=30,
                call_id="calc-2",
            ),
            text_response("The increase is 25%."),
        ],
    )

    result = await agent.run(
        "Use the calculator percentage_change "
        "operation for 24 and 30."
    )

    assert result.success

    assert result.total_tool_calls == 2

    assert result.correction_retries == 1

    assert (
        result.reliability.tool_execution_contract_failures
        == 1
    )


@pytest.mark.asyncio
async def test_failed_tool_does_not_satisfy_contract(
    agent_class,
):

    agent, _ = make_agent(
        agent_class,
        [
            calculator_response(
                operation="divide",
                a=10,
                b=0,
            ),
            text_response(
                "The calculation is complete."
            ),
        ],
        retries=0,
    )

    result = await agent.run(
        "Use the calculator to divide 10 by 0."
    )

    assert not result.success

    assert result.total_tool_calls == 1

    assert not result.traces[0].tool_result.success

    assert result.status == AgentStatus.INVALID_RESPONSE


@pytest.mark.asyncio
async def test_conversation_without_required_tool(
    agent_class,
):

    agent, _ = make_agent(
        agent_class,
        [
            text_response("Hello!"),
        ],
    )

    result = await agent.run("Hello!")

    assert result.success

    assert result.total_tool_calls == 0

    assert result.correction_retries == 0


@pytest.mark.asyncio
async def test_negated_calculator_requirement(
    agent_class,
):

    agent, _ = make_agent(
        agent_class,
        [
            text_response(
                "Multiplication is repeated addition."
            ),
        ],
    )

    result = await agent.run(
        "Do not use the calculator. "
        "Explain multiplication conceptually."
    )

    assert result.success

    assert result.total_tool_calls == 0


@pytest.mark.asyncio
async def test_historical_execution_not_reused(
    agent_class,
):

    agent, _ = make_agent(
        agent_class,
        [
            calculator_response(),
            text_response("The result is 56."),
            text_response("The result is 56."),
        ],
        retries=0,
    )

    question = (
        "Use the calculator to multiply 7 by 8."
    )

    first = await agent.run(question)

    second = await agent.run(
        question,
        history=[
            {
                "role": "user",
                "content": question,
            },
            {
                "role": "assistant",
                "content": first.answer,
            },
        ],
    )

    assert first.success

    assert not second.success

    assert second.total_tool_calls == 0

    assert second.status == AgentStatus.INVALID_RESPONSE