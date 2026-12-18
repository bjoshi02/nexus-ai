
import asyncio
import json

from unittest.mock import AsyncMock, Mock

import pytest

from backend.app.agents.agent import Agent
from backend.app.agents.graph.graph_agent import GraphAgent

from backend.app.agents.models import (
    AgentLLMResponse,
    ToolCall,
    ToolResult,
)

from backend.app.agents.state import (
    AgentConfig,
    AgentStatus,
)

from backend.app.agents.tool_registry import ToolRegistry
from backend.app.agents.tools.calculator import CalculatorTool
from backend.app.agents.tools.random_number import RandomNumberTool


class ConcurrencyTracker:

    def __init__(self):
        self.active = 0
        self.peak = 0
        self.completed = []

    async def execute(self, call):

        self.active += 1
        self.peak = max(self.peak, self.active)

        try:
            arguments = json.loads(call.arguments)

            await asyncio.sleep(
                arguments.get("a", 1) * 0.01
            )

            self.completed.append(call.id)

            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                success=True,
                output={
                    "result": arguments.get("a", 1)
                },
            )

        finally:
            self.active -= 1


def make_call(
    call_id,
    a=1,
    name="calculator",
):
    return ToolCall(
        id=call_id,
        name=name,
        arguments=json.dumps({
            "operation": "multiply",
            "a": a,
            "b": 2,
        }),
    )


@pytest.fixture(
    params=[Agent, GraphAgent],
    ids=["custom", "langgraph"],
)
def agent_class(request):
    return request.param


def make_agent(
    agent_class,
    calls,
    parallel=False,
    limit=3,
    max_tool_calls=15,
    guard=None,
):
    registry = ToolRegistry()

    registry.register(CalculatorTool())
    registry.register(RandomNumberTool())

    llm = AsyncMock()

    llm.generate_with_tools.side_effect = [
        AgentLLMResponse(
            tool_calls=calls,
            finish_reason="tool_calls",
        ),
        AgentLLMResponse(
            content="Execution completed.",
            finish_reason="stop",
        ),
    ]

    agent = agent_class(
        llm_service=llm,
        registry=registry,
        config=AgentConfig(
            enable_parallel_tools=parallel,
            max_parallel_tools=limit,
            max_tool_calls=max_tool_calls,
        ),
        execution_guard=guard,
    )

    tracker = ConcurrencyTracker()

    agent.executor.execute = AsyncMock(
        side_effect=tracker.execute
    )

    return agent, tracker


@pytest.mark.asyncio
async def test_sequential_default(agent_class):

    calls = [
        make_call(f"call_{i}")
        for i in range(3)
    ]

    agent, tracker = make_agent(
        agent_class,
        calls,
    )

    result = await agent.run("Perform operations")

    assert result.success
    assert result.total_tool_calls == 3
    assert tracker.peak == 1


@pytest.mark.asyncio
async def test_parallel_execution(agent_class):

    calls = [
        make_call(f"call_{i}")
        for i in range(3)
    ]

    agent, tracker = make_agent(
        agent_class,
        calls,
        parallel=True,
    )

    result = await agent.run("Perform operations")

    assert result.success
    assert result.total_tool_calls == 3
    assert tracker.peak == 3


@pytest.mark.asyncio
async def test_concurrency_limit(agent_class):

    calls = [
        make_call(f"call_{i}")
        for i in range(7)
    ]

    agent, tracker = make_agent(
        agent_class,
        calls,
        parallel=True,
        limit=2,
    )

    result = await agent.run("Perform operations")

    assert result.success
    assert result.total_tool_calls == 7
    assert tracker.peak == 2


@pytest.mark.asyncio
async def test_observation_order(agent_class):

    calls = [
        make_call("slow", a=5),
        make_call("fast", a=1),
        make_call("medium", a=3),
    ]

    agent, tracker = make_agent(
        agent_class,
        calls,
        parallel=True,
    )

    result = await agent.run("Perform operations")

    assert result.success

    assert tracker.completed == [
        "fast",
        "medium",
        "slow",
    ]

    assert [
        trace.tool_call.id
        for trace in result.traces
    ] == [
        "slow",
        "fast",
        "medium",
    ]

    messages = (
        agent.llm_service.generate_with_tools
        .call_args_list[1]
        .kwargs["messages"]
    )

    assert [
        message["tool_call_id"]
        for message in messages
        if message["role"] == "tool"
    ] == [
        "slow",
        "fast",
        "medium",
    ]


@pytest.mark.asyncio
async def test_unsafe_tool_fallback(agent_class):

    calls = [
        make_call("calculator_1"),
        make_call(
            "random_1",
            name="random_number",
        ),
    ]

    agent, tracker = make_agent(
        agent_class,
        calls,
        parallel=True,
    )

    result = await agent.run("Perform operations")

    assert result.success
    assert result.total_tool_calls == 2
    assert tracker.peak == 1


@pytest.mark.asyncio
async def test_tool_budget_enforced(agent_class):

    calls = [
        make_call(f"call_{i}")
        for i in range(3)
    ]

    agent, tracker = make_agent(
        agent_class,
        calls,
        parallel=True,
        max_tool_calls=2,
    )

    result = await agent.run("Perform operations")

    assert result.status == AgentStatus.MAX_TOOL_CALLS
    assert result.total_tool_calls == 0

    agent.executor.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_partial_tool_failure(agent_class):

    calls = [
        make_call(f"call_{i}")
        for i in range(3)
    ]

    agent, tracker = make_agent(
        agent_class,
        calls,
        parallel=True,
    )

    async def execute(call):

        if call.id == "call_1":
            raise RuntimeError(
                "Unexpected execution failure"
            )

        return await tracker.execute(call)

    agent.executor.execute.side_effect = execute

    result = await agent.run("Perform operations")

    assert result.total_tool_calls == 3

    assert [
        trace.tool_result.success
        for trace in result.traces
    ] == [True, False, True]

    assert result.traces[1].tool_result.error == (
        "Internal tool execution error"
    )


@pytest.mark.asyncio
async def test_wall_clock_metrics(agent_class):

    calls = [
        make_call(f"call_{i}", a=5)
        for i in range(3)
    ]

    agent, tracker = make_agent(
        agent_class,
        calls,
        parallel=True,
    )

    result = await agent.run("Perform operations")

    assert result.success
    assert result.tool_wall_duration_ms > 0

    assert (
        result.tool_wall_duration_ms
        < result.tool_duration_ms
    )


@pytest.mark.asyncio
async def test_guarded_execution_is_sequential(
    agent_class,
):
    guard = Mock()
    guard.validate.return_value = None

    calls = [
        make_call("call_1"),
        make_call("call_2"),
    ]

    agent, tracker = make_agent(
        agent_class,
        calls,
        parallel=True,
        guard=guard,
    )

    result = await agent.run("Perform operations")

    assert result.success
    assert tracker.peak == 1
    assert guard.validate.call_count == 2
