import json
from unittest.mock import AsyncMock

import pytest

from backend.app.agents.agent import Agent
from backend.app.agents.models import (
    AgentLLMResponse,
    ToolCall,
)
from backend.app.agents.response_validator import (
    AgentResponseValidator,
)
from backend.app.agents.state import (
    AgentConfig,
    AgentStatus,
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


SIMULATED_RESPONSE = """
I will use the calculator.

{
    "name": "calculator",
    "parameters": {
        "operation": "multiply",
        "a": 18,
        "b": 7
    }
}
""".strip()


@pytest.fixture
def registry():

    registry = ToolRegistry()

    registry.register(CalculatorTool())

    return registry


def native_response(
    operation="multiply",
    a=18,
    b=7,
    call_id="call_1",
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
        ],
        finish_reason="tool_calls",
    )


def text_response(content):

    return AgentLLMResponse(
        content=content,
        finish_reason="stop",
    )


@pytest.mark.parametrize(
    "content",
    [
        SIMULATED_RESPONSE,
        (
            '{"name":"calculator",'
            '"arguments":{"a":18,"b":7}}'
        ),
        (
            '{"tool":"calculator",'
            '"parameters":{"a":18,"b":7}}'
        ),
        (
            '{"tool_name":"calculator",'
            '"arguments":{"a":18,"b":7}}'
        ),
    ],
)
def test_detect_simulated_tool_call(content):

    assert (
        AgentResponseValidator
        .contains_simulated_tool_call(
            content,
            ["calculator"],
        )
    )


@pytest.mark.parametrize(
    "content",
    [
        "Hello! How can I help you?",
        "The answer is 126.",
        "The calculator returned 126.",
        '{"result":126}',
        '{"name":"unknown","parameters":{}}',
        "",
    ],
)
def test_normal_response_not_rejected(content):

    assert not (
        AgentResponseValidator
        .contains_simulated_tool_call(
            content,
            ["calculator"],
        )
    )


@pytest.mark.asyncio
async def test_simulated_call_recovery(registry):

    llm = AsyncMock()

    llm.generate_with_tools.side_effect = [
        text_response(SIMULATED_RESPONSE),
        native_response(),
        text_response("The answer is 126."),
    ]

    agent = Agent(llm, registry)

    result = await agent.run(
        "Multiply 18 by 7"
    )

    assert result.success
    assert result.iterations == 3
    assert result.correction_retries == 1
    assert result.total_tool_calls == 1

    assert (
        result.traces[0]
        .tool_result.output["result"]
        == 126
    )


@pytest.mark.asyncio
async def test_correction_retry_exhaustion(registry):

    llm = AsyncMock()

    llm.generate_with_tools.return_value = (
        text_response(SIMULATED_RESPONSE)
    )

    agent = Agent(
        llm,
        registry,
        config=AgentConfig(
            max_correction_retries=2,
        ),
    )

    result = await agent.run(
        "Multiply 18 by 7"
    )

    assert not result.success

    assert (
        result.status
        == AgentStatus.INVALID_RESPONSE
    )

    assert result.iterations == 3
    assert result.correction_retries == 2
    assert result.total_tool_calls == 0
    assert result.answer is None


@pytest.mark.asyncio
async def test_correction_disabled(registry):

    llm = AsyncMock()

    llm.generate_with_tools.return_value = (
        text_response(SIMULATED_RESPONSE)
    )

    agent = Agent(
        llm,
        registry,
        config=AgentConfig(
            max_correction_retries=0,
        ),
    )

    result = await agent.run(
        "Multiply 18 by 7"
    )

    assert (
        result.status
        == AgentStatus.INVALID_RESPONSE
    )

    assert result.iterations == 1
    assert result.correction_retries == 0


@pytest.mark.asyncio
async def test_correction_respects_iteration_limit(
    registry,
):

    llm = AsyncMock()

    llm.generate_with_tools.return_value = (
        text_response(SIMULATED_RESPONSE)
    )

    agent = Agent(
        llm,
        registry,
        config=AgentConfig(
            max_iterations=1,
            max_correction_retries=2,
        ),
    )

    result = await agent.run(
        "Multiply 18 by 7"
    )

    assert (
        result.status
        == AgentStatus.INVALID_RESPONSE
    )

    assert result.iterations == 1
    assert result.correction_retries == 0


@pytest.mark.asyncio
async def test_correction_feedback_in_history(
    registry,
):

    llm = AsyncMock()

    snapshots = []

    async def generate(**kwargs):

        snapshots.append([
            message.copy()
            for message in kwargs["messages"]
        ])

        if len(snapshots) == 1:
            return text_response(
                SIMULATED_RESPONSE
            )

        if len(snapshots) == 2:
            return native_response()

        return text_response("126")

    llm.generate_with_tools.side_effect = generate

    agent = Agent(llm, registry)

    result = await agent.run(
        "Multiply 18 by 7"
    )

    assert result.success

    second_request = snapshots[1]

    assert second_request[-2]["role"] == "assistant"

    assert second_request[-1]["role"] == "user"

    assert (
        "No tool was executed"
        in second_request[-1]["content"]
    )


@pytest.mark.asyncio
async def test_native_calls_take_precedence(registry):

    llm = AsyncMock()

    response = native_response()

    response.content = SIMULATED_RESPONSE

    llm.generate_with_tools.side_effect = [
        response,
        text_response("126"),
    ]

    agent = Agent(llm, registry)

    result = await agent.run(
        "Multiply 18 by 7"
    )

    assert result.success
    assert result.correction_retries == 0
    assert result.total_tool_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "a,b,expected",
    [
        (160, 15, 24),
        (200, 10, 20),
        (100, 0, 0),
        (100, 150, 150),
        (0, 25, 0),
        (-100, 10, -10),
    ],
)
async def test_percentage_of(
    registry,
    a,
    b,
    expected,
):

    executor = ToolExecutor(registry)

    call = native_response(
        operation="percentage_of",
        a=a,
        b=b,
    ).tool_calls[0]

    result = await executor.execute(call)

    assert result.success

    assert (
        result.output["result"]
        == pytest.approx(expected)
    )


@pytest.mark.asyncio
async def test_dependent_calculation_after_correction(
    registry,
):

    llm = AsyncMock()

    llm.generate_with_tools.side_effect = [
        text_response(SIMULATED_RESPONSE),
        native_response(
            "multiply", 18, 7, "call_1"
        ),
        native_response(
            "add", 126, 34, "call_2"
        ),
        native_response(
            "percentage_of", 160, 15, "call_3"
        ),
        text_response("The answer is 24."),
    ]

    agent = Agent(llm, registry)

    result = await agent.run(
        "Multiply 18 by 7, add 34, "
        "then calculate 15 percent of the result."
    )

    assert result.success
    assert result.iterations == 5
    assert result.correction_retries == 1
    assert result.total_tool_calls == 3

    outputs = [
        trace.tool_result.output["result"]
        for trace in result.traces
    ]

    assert outputs == [126, 160, 24]