
from unittest.mock import AsyncMock

import pytest

from backend.app.agents.graph.graph_agent import (
    GraphAgent,
)
from backend.app.agents.models import (
    AgentLLMResponse,
    ToolCall,
)
from backend.app.agents.state import (
    AgentConfig,
    AgentStatus,
)
from backend.app.agents.tool_registry import (
    ToolRegistry,
)
from backend.app.agents.tools.calculator import (
    CalculatorTool,
)


def create_test_agent(
    responses,
    config=None,
):

    service = AsyncMock()

    service.generate_with_tools.side_effect = (
        responses
    )

    registry = ToolRegistry()

    registry.register(
        CalculatorTool()
    )

    agent = GraphAgent(
        llm_service=service,
        registry=registry,
        config=config or AgentConfig(),
    )

    return agent, service


def calculator_response(
    call_id,
    arguments,
):

    return AgentLLMResponse(
        tool_calls=[
            ToolCall(
                id=call_id,
                name="calculator",
                arguments=arguments,
            )
        ],
        finish_reason="tool_calls",
    )


@pytest.mark.asyncio
async def test_direct_answer():

    agent, service = create_test_agent([
        AgentLLMResponse(
            content="Hello!",
            finish_reason="stop",
        ),
    ])

    result = await agent.run("Hello")

    assert result.success
    assert result.answer == "Hello!"
    assert result.iterations == 1
    assert result.total_tool_calls == 0

    service.generate_with_tools.assert_awaited_once()


@pytest.mark.asyncio
async def test_single_tool_execution():

    agent, _ = create_test_agent([
        calculator_response(
            "call_1",
            '{"operation":"multiply","a":25,"b":16}',
        ),
        AgentLLMResponse(
            content="The result is 400.",
            finish_reason="stop",
        ),
    ])

    result = await agent.run(
        "Multiply 25 by 16"
    )

    assert result.success
    assert result.iterations == 2
    assert result.total_tool_calls == 1

    assert result.traces[0].tool_result.success

    assert (
        result.traces[0].tool_result.output["result"]
        == 400
    )


@pytest.mark.asyncio
async def test_dependent_tool_execution():

    agent, service = create_test_agent([
        calculator_response(
            "call_1",
            '{"operation":"multiply","a":12,"b":8}',
        ),
        calculator_response(
            "call_2",
            '{"operation":"percentage_of","a":96,"b":25}',
        ),
        AgentLLMResponse(
            content="The final answer is 24.",
            finish_reason="stop",
        ),
    ])

    result = await agent.run(
        "Multiply 12 by 8, then calculate 25 percent."
    )

    assert result.success
    assert result.iterations == 3
    assert result.total_tool_calls == 2

    assert (
        result.traces[0].tool_result.output["result"]
        == 96
    )

    assert (
        result.traces[1].tool_result.output["result"]
        == 24
    )

    second_request = (
        service.generate_with_tools
        .await_args_list[1].kwargs
    )

    assert any(
        message["role"] == "tool"
        and message["tool_call_id"] == "call_1"
        and "96" in message["content"]
        for message in second_request["messages"]
    )


@pytest.mark.asyncio
async def test_iteration_limit():

    agent, _ = create_test_agent(
        responses=[
            calculator_response(
                "call_1",
                '{"operation":"multiply","a":2,"b":3}',
            ),
        ],
        config=AgentConfig(
            max_iterations=1,
        ),
    )

    result = await agent.run("Calculate 2 times 3")

    assert result.status == AgentStatus.MAX_ITERATIONS
    assert result.iterations == 1
    assert result.total_tool_calls == 1


@pytest.mark.asyncio
async def test_tool_call_limit():

    agent, _ = create_test_agent(
        responses=[
            calculator_response(
                "call_1",
                '{"operation":"multiply","a":2,"b":3}',
            ),
            calculator_response(
                "call_2",
                '{"operation":"multiply","a":4,"b":5}',
            ),
        ],
        config=AgentConfig(
            max_tool_calls=1,
        ),
    )

    result = await agent.run(
        "Perform two calculations"
    )

    assert result.status == AgentStatus.MAX_TOOL_CALLS
    assert result.total_tool_calls == 1


@pytest.mark.asyncio
async def test_llm_failure():

    agent, _ = create_test_agent([
        RuntimeError("Provider unavailable"),
    ])

    result = await agent.run("Hello")

    assert result.status == AgentStatus.FAILED
    assert result.answer is None
    assert result.error is not None
    assert result.iterations == 1


@pytest.mark.asyncio
async def test_execution_state_isolation():

    agent, _ = create_test_agent([
        AgentLLMResponse(content="First answer"),
        AgentLLMResponse(content="Second answer"),
    ])

    first = await agent.run("First question")

    second = await agent.run("Second question")

    assert first.success
    assert second.success

    assert first.answer == "First answer"
    assert second.answer == "Second answer"

    assert first.iterations == 1
    assert second.iterations == 1
