import json
from unittest.mock import AsyncMock

import pytest

from backend.app.agents.agent import Agent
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


@pytest.fixture
def registry():

    registry = ToolRegistry()

    registry.register(CalculatorTool())

    return registry


@pytest.fixture
def llm():

    return AsyncMock()


def tool_response(
    operation="add",
    a=10,
    b=20,
    call_id="call_1",
    name="calculator",
):

    return AgentLLMResponse(
        tool_calls=[
            ToolCall(
                id=call_id,
                name=name,
                arguments=json.dumps({
                    "operation": operation,
                    "a": a,
                    "b": b,
                }),
            )
        ],
        finish_reason="tool_calls",
    )


def final_response(content="Final answer"):

    return AgentLLMResponse(
        content=content,
        finish_reason="stop",
    )


@pytest.mark.asyncio
async def test_direct_answer(llm, registry):

    llm.generate_with_tools.return_value = (
        final_response("Hello!")
    )

    agent = Agent(llm, registry)

    result = await agent.run("Hello")

    assert result.success is True
    assert result.answer == "Hello!"
    assert result.iterations == 1
    assert result.total_tool_calls == 0
    assert result.traces == []


@pytest.mark.asyncio
async def test_single_tool_execution(llm, registry):

    llm.generate_with_tools.side_effect = [
        tool_response(),
        final_response("The answer is 30"),
    ]

    agent = Agent(llm, registry)

    result = await agent.run("Add 10 and 20")

    assert result.success is True
    assert result.iterations == 2
    assert result.total_tool_calls == 1
    assert len(result.traces) == 1

    assert (
        result.traces[0]
        .tool_result.output["result"]
        == 30
    )


@pytest.mark.asyncio
async def test_multi_step_execution(llm, registry):

    llm.generate_with_tools.side_effect = [
        tool_response(
            "multiply", 18, 7, "call_1"
        ),
        tool_response(
            "add", 126, 34, "call_2"
        ),
        tool_response(
            "multiply", 160, 0.15, "call_3"
        ),
        final_response("The answer is 24"),
    ]

    agent = Agent(llm, registry)

    result = await agent.run(
        "Multiply 18 by 7, add 34, "
        "then calculate 15 percent"
    )

    assert result.success is True
    assert result.iterations == 4
    assert result.total_tool_calls == 3

    outputs = [
        trace.tool_result.output["result"]
        for trace in result.traces
    ]

    assert outputs == [126, 160, 24]


@pytest.mark.asyncio
async def test_multiple_calls_in_one_response(
    llm,
    registry,
):

    first = tool_response(
        "add", 10, 20, "call_1"
    )

    second = tool_response(
        "multiply", 5, 6, "call_2"
    )

    llm.generate_with_tools.side_effect = [
        AgentLLMResponse(
            tool_calls=[
                first.tool_calls[0],
                second.tool_calls[0],
            ]
        ),
        final_response("Both results are 30"),
    ]

    agent = Agent(llm, registry)

    result = await agent.run(
        "Calculate 10+20 and 5*6"
    )

    assert result.success is True
    assert result.iterations == 2
    assert result.total_tool_calls == 2

    assert all(
        trace.iteration == 1
        for trace in result.traces
    )


@pytest.mark.asyncio
async def test_tool_error_recovery(llm, registry):

    llm.generate_with_tools.side_effect = [
        tool_response(
            "division", 100, 5, "call_1"
        ),
        tool_response(
            "divide", 100, 5, "call_2"
        ),
        final_response("The answer is 20"),
    ]

    agent = Agent(llm, registry)

    result = await agent.run(
        "Divide 100 by 5"
    )

    assert result.success is True
    assert result.iterations == 3

    assert (
        result.traces[0].tool_result.success
        is False
    )

    assert (
        result.traces[1].tool_result.success
        is True
    )


@pytest.mark.asyncio
async def test_unknown_tool_recovery(llm, registry):

    llm.generate_with_tools.side_effect = [
        tool_response(
            name="unknown_tool",
            call_id="call_1",
        ),
        tool_response(
            call_id="call_2",
        ),
        final_response("The answer is 30"),
    ]

    agent = Agent(llm, registry)

    result = await agent.run("Add 10 and 20")

    assert result.success is True

    assert (
        result.traces[0].tool_result.error
        == "Unknown tool"
    )

    assert result.traces[1].tool_result.success


@pytest.mark.asyncio
async def test_max_iterations(llm, registry):

    llm.generate_with_tools.side_effect = [
        tool_response(call_id="call_1"),
        tool_response(call_id="call_2"),
        tool_response(call_id="call_3"),
    ]

    agent = Agent(
        llm,
        registry,
        config=AgentConfig(
            max_iterations=3,
        ),
    )

    result = await agent.run("Calculate")

    assert result.success is False

    assert (
        result.status
        == AgentStatus.MAX_ITERATIONS
    )

    assert result.iterations == 3
    assert result.total_tool_calls == 3


@pytest.mark.asyncio
async def test_max_tool_calls(llm, registry):

    llm.generate_with_tools.side_effect = [
        tool_response(call_id="call_1"),
        tool_response(call_id="call_2"),
        tool_response(call_id="call_3"),
    ]

    agent = Agent(
        llm,
        registry,
        config=AgentConfig(
            max_iterations=10,
            max_tool_calls=2,
        ),
    )

    result = await agent.run("Calculate")

    assert result.success is False

    assert (
        result.status
        == AgentStatus.MAX_TOOL_CALLS
    )

    assert result.total_tool_calls == 2


@pytest.mark.asyncio
async def test_batch_exceeds_tool_budget(
    llm,
    registry,
):

    first = tool_response(call_id="call_1")
    second = tool_response(call_id="call_2")

    llm.generate_with_tools.return_value = (
        AgentLLMResponse(
            tool_calls=[
                first.tool_calls[0],
                second.tool_calls[0],
            ]
        )
    )

    agent = Agent(
        llm,
        registry,
        config=AgentConfig(
            max_tool_calls=1,
        ),
    )

    result = await agent.run("Calculate")

    assert (
        result.status
        == AgentStatus.MAX_TOOL_CALLS
    )

    assert result.total_tool_calls == 0


@pytest.mark.asyncio
async def test_llm_failure(llm, registry):

    llm.generate_with_tools.side_effect = (
        RuntimeError("Provider unavailable")
    )

    agent = Agent(llm, registry)

    result = await agent.run("Hello")

    assert result.success is False
    assert result.status == AgentStatus.FAILED
    assert result.error is not None


@pytest.mark.asyncio
async def test_empty_question(llm, registry):

    agent = Agent(llm, registry)

    with pytest.raises(ValueError):

        await agent.run("   ")

    llm.generate_with_tools.assert_not_awaited()


@pytest.mark.asyncio
async def test_message_history(llm, registry):

    snapshots = []

    async def generate(**kwargs):

        snapshots.append([
            message.copy()
            for message in kwargs["messages"]
        ])

        if len(snapshots) == 1:
            return tool_response()

        return final_response("30")

    llm.generate_with_tools.side_effect = (
        generate
    )

    agent = Agent(llm, registry)

    result = await agent.run("Add 10 and 20")

    assert result.success

    second_request = snapshots[1]

    roles = [
        message["role"]
        for message in second_request
    ]

    assert roles == [
        "system",
        "user",
        "assistant",
        "tool",
    ]

    assert (
        second_request[2]["tool_calls"][0]["id"]
        == second_request[3]["tool_call_id"]
    )


@pytest.mark.asyncio
async def test_execution_metrics(llm, registry):

    llm.generate_with_tools.side_effect = [
        tool_response(),
        final_response("30"),
    ]

    agent = Agent(llm, registry)

    result = await agent.run("Add 10 and 20")

    assert result.duration_ms >= 0
    assert result.llm_duration_ms >= 0
    assert result.tool_duration_ms >= 0

    assert (
        result.duration_ms
        >= result.llm_duration_ms
    )

    assert (
        result.duration_ms
        >= result.tool_duration_ms
    )

    assert result.traces[0].duration_ms >= 0


@pytest.mark.asyncio
async def test_execution_state_isolation(
    llm,
    registry,
):

    llm.generate_with_tools.side_effect = [
        tool_response(),
        final_response("30"),
        final_response("Hello"),
    ]

    agent = Agent(llm, registry)

    first = await agent.run("Add 10 and 20")
    second = await agent.run("Hello")

    assert first.total_tool_calls == 1
    assert second.total_tool_calls == 0
    assert second.iterations == 1
    assert second.traces == []