import json
from unittest.mock import AsyncMock, patch

import pytest

from backend.app.agents.agent import Agent
from backend.app.agents.models import (
    AgentLLMResponse,
    ToolCall,
)
from backend.app.agents.tool_executor import (
    ToolExecutor,
)
from backend.app.agents.tool_registry import (
    ToolRegistry,
)
from backend.app.agents.tools.calculator import (
    CalculatorTool,
)
from backend.app.agents.tools.random_number import (
    RandomNumberTool,
)
from backend.evaluation.dependent_tool_demo import (
    validate_execution,
)


@pytest.fixture
def registry():

    registry = ToolRegistry()

    registry.register(RandomNumberTool())
    registry.register(CalculatorTool())

    return registry


def make_call(
    name,
    arguments,
    call_id="call_1",
):

    return ToolCall(
        id=call_id,
        name=name,
        arguments=json.dumps(arguments),
    )


def tool_response(*calls):

    return AgentLLMResponse(
        tool_calls=list(calls),
        finish_reason="tool_calls",
    )


def final_response(content):

    return AgentLLMResponse(
        content=content,
        finish_reason="stop",
    )


@pytest.mark.asyncio
async def test_random_number_range(registry):

    executor = ToolExecutor(registry)

    for _ in range(20):

        result = await executor.execute(
            make_call(
                "random_number",
                {
                    "minimum": 1000,
                    "maximum": 9999,
                },
            )
        )

        assert result.success

        assert (
            1000
            <= result.output["result"]
            <= 9999
        )


@pytest.mark.asyncio
async def test_random_number_equal_bounds(registry):

    executor = ToolExecutor(registry)

    result = await executor.execute(
        make_call(
            "random_number",
            {
                "minimum": 42,
                "maximum": 42,
            },
        )
    )

    assert result.success
    assert result.output["result"] == 42


@pytest.mark.asyncio
async def test_random_number_invalid_bounds(registry):

    executor = ToolExecutor(registry)

    result = await executor.execute(
        make_call(
            "random_number",
            {
                "minimum": 100,
                "maximum": 10,
            },
        )
    )

    assert not result.success

    assert (
        "Minimum cannot exceed maximum"
        in result.error
    )


@pytest.mark.asyncio
async def test_random_number_missing_argument(registry):

    executor = ToolExecutor(registry)

    result = await executor.execute(
        make_call(
            "random_number",
            {"minimum": 100},
        )
    )

    assert not result.success


@pytest.mark.asyncio
async def test_random_number_negative_bounds(registry):

    executor = ToolExecutor(registry)

    result = await executor.execute(
        make_call(
            "random_number",
            {
                "minimum": -100,
                "maximum": -10,
            },
        )
    )

    assert result.success

    assert (
        -100
        <= result.output["result"]
        <= -10
    )


@pytest.mark.asyncio
async def test_genuine_dependent_execution(registry):

    llm = AsyncMock()

    async def generate(**kwargs):

        messages = kwargs["messages"]

        observations = [
            json.loads(message["content"])
            for message in messages
            if message["role"] == "tool"
        ]

        if len(observations) == 0:

            return tool_response(
                make_call(
                    "random_number",
                    {
                        "minimum": 1000,
                        "maximum": 9999,
                    },
                    "call_1",
                )
            )

        if len(observations) == 1:

            random_value = (
                observations[-1]["output"]["result"]
            )

            return tool_response(
                make_call(
                    "calculator",
                    {
                        "operation": "multiply",
                        "a": random_value,
                        "b": 7,
                    },
                    "call_2",
                )
            )

        if len(observations) == 2:

            multiplied_value = (
                observations[-1]["output"]["result"]
            )

            return tool_response(
                make_call(
                    "calculator",
                    {
                        "operation": "percentage_of",
                        "a": multiplied_value,
                        "b": 15,
                    },
                    "call_3",
                )
            )

        final_value = (
            observations[-1]["output"]["result"]
        )

        return final_response(
            f"The final result is {final_value}"
        )

    llm.generate_with_tools.side_effect = generate

    agent = Agent(llm, registry)

    with patch(
        "backend.app.agents.tools.random_number"
        ".secrets.randbelow",
        return_value=3827,
    ):

        result = await agent.run(
            "Generate a random number, multiply "
            "by 7 and calculate 15 percent."
        )

    assert result.success
    assert result.iterations == 4
    assert result.total_tool_calls == 3

    assert [
        trace.iteration
        for trace in result.traces
    ] == [1, 2, 3]

    outputs = [
        trace.tool_result.output["result"]
        for trace in result.traces
    ]

    assert outputs == pytest.approx([
        4827,
        33789,
        5068.35,
    ])

    checks = validate_execution(result)

    assert all(checks.values()), checks


@pytest.mark.asyncio
async def test_batched_dependencies_rejected(registry):

    llm = AsyncMock()

    llm.generate_with_tools.side_effect = [
        tool_response(
            make_call(
                "random_number",
                {
                    "minimum": 1000,
                    "maximum": 9999,
                },
                "call_1",
            ),
            make_call(
                "calculator",
                {
                    "operation": "multiply",
                    "a": 4827,
                    "b": 7,
                },
                "call_2",
            ),
            make_call(
                "calculator",
                {
                    "operation": "percentage_of",
                    "a": 33789,
                    "b": 15,
                },
                "call_3",
            ),
        ),
        final_response(
            "The final result is 5068.35"
        ),
    ]

    agent = Agent(llm, registry)

    with patch(
        "backend.app.agents.tools.random_number"
        ".secrets.randbelow",
        return_value=3827,
    ):

        result = await agent.run(
            "Perform dependent calculations"
        )

    assert result.success
    assert result.iterations == 2

    checks = validate_execution(result)

    assert checks["percentage_correct"]

    assert not checks["separate_iterations"]

    assert not all(checks.values())


@pytest.mark.asyncio
async def test_incorrect_dependency_rejected(registry):

    llm = AsyncMock()

    llm.generate_with_tools.side_effect = [
        tool_response(
            make_call(
                "random_number",
                {
                    "minimum": 1000,
                    "maximum": 9999,
                },
                "call_1",
            )
        ),
        tool_response(
            make_call(
                "calculator",
                {
                    "operation": "multiply",
                    "a": 5000,
                    "b": 7,
                },
                "call_2",
            )
        ),
        tool_response(
            make_call(
                "calculator",
                {
                    "operation": "percentage_of",
                    "a": 35000,
                    "b": 15,
                },
                "call_3",
            )
        ),
        final_response(
            "The final result is 5250"
        ),
    ]

    agent = Agent(llm, registry)

    with patch(
        "backend.app.agents.tools.random_number"
        ".secrets.randbelow",
        return_value=3827,
    ):

        result = await agent.run(
            "Perform dependent calculations"
        )

    checks = validate_execution(result)

    assert checks["separate_iterations"]

    assert not checks["multiplication_dependency"]

    assert not checks["percentage_correct"]

    assert not all(checks.values())