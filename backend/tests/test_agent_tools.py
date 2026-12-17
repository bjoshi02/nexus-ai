import asyncio
import json

import pytest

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


@pytest.fixture
def registry():
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    return registry


@pytest.fixture
def executor(registry):
    return ToolExecutor(registry)


def make_call(
    operation="add",
    a=10,
    b=20,
    name="calculator",
):
    return ToolCall(
        id="call_1",
        name=name,
        arguments=json.dumps({
            "operation": operation,
            "a": a,
            "b": b,
        }),
    )


def test_tool_registration(registry):

    assert "calculator" in registry
    assert len(registry) == 1
    assert registry.list_tools() == ["calculator"]


def test_duplicate_registration(registry):

    with pytest.raises(ValueError):
        registry.register(CalculatorTool())


def test_unknown_tool(registry):

    with pytest.raises(KeyError):
        registry.get("unknown")


def test_unregister_tool(registry):

    registry.unregister("calculator")

    assert "calculator" not in registry
    assert len(registry) == 0


def test_tool_schema(registry):

    schema = registry.get_schemas()[0]

    assert schema["type"] == "function"

    function = schema["function"]

    assert function["name"] == "calculator"

    assert set(
        function["parameters"]["required"]
    ) == {"operation", "a", "b"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation,a,b,expected",
    [
        ("add", 10, 20, 30),
        ("subtract", 20, 10, 10),
        ("multiply", 10, 20, 200),
        ("divide", 20, 10, 2),
        ("power", 2, 3, 8),
        ("percentage_change", 24, 30, 25),
    ],
)
async def test_calculator_operations(
    executor,
    operation,
    a,
    b,
    expected,
):

    result = await executor.execute(
        make_call(operation, a, b)
    )

    assert result.success is True
    assert result.output["result"] == pytest.approx(
        expected
    )


@pytest.mark.asyncio
async def test_division_by_zero(executor):

    result = await executor.execute(
        make_call("divide", 10, 0)
    )

    assert result.success is False
    assert "zero" in result.error.lower()


@pytest.mark.asyncio
async def test_invalid_operation(executor):

    result = await executor.execute(
        make_call("unknown")
    )

    assert result.success is False
    assert "validation" in result.error.lower()


@pytest.mark.asyncio
async def test_invalid_json(executor):

    result = await executor.execute(
        ToolCall(
            id="call_1",
            name="calculator",
            arguments="{invalid",
        )
    )

    assert result.success is False
    assert result.error == "Invalid JSON arguments"


@pytest.mark.asyncio
async def test_missing_arguments(executor):

    result = await executor.execute(
        ToolCall(
            id="call_1",
            name="calculator",
            arguments='{"operation": "add"}',
        )
    )

    assert result.success is False


@pytest.mark.asyncio
async def test_unknown_tool_execution(executor):

    result = await executor.execute(
        make_call(name="unknown")
    )

    assert result.success is False
    assert result.error == "Unknown tool"


@pytest.mark.asyncio
async def test_extra_arguments(executor):

    result = await executor.execute(
        ToolCall(
            id="call_1",
            name="calculator",
            arguments=json.dumps({
                "operation": "add",
                "a": 10,
                "b": 20,
                "unexpected": True,
            }),
        )
    )

    assert result.success is False


@pytest.mark.asyncio
async def test_non_finite_arguments(executor):

    result = await executor.execute(
        make_call("add", float("inf"), 10)
    )

    assert result.success is False


@pytest.mark.asyncio
async def test_tool_timeout(registry, monkeypatch):

    async def slow_execute(**kwargs):
        await asyncio.sleep(1)

    monkeypatch.setattr(
        registry.get("calculator"),
        "execute",
        slow_execute,
    )

    executor = ToolExecutor(
        registry,
        timeout=0.01,
    )

    result = await executor.execute(make_call())

    assert result.success is False
    assert result.error == "Tool execution timed out"


def test_assistant_message_serialization():

    response = AgentLLMResponse(
        tool_calls=[make_call()]
    )

    message = response.to_message()

    assert message["role"] == "assistant"
    assert message["tool_calls"][0]["id"] == "call_1"

    assert (
        message["tool_calls"][0]["function"]["name"]
        == "calculator"
    )


@pytest.mark.asyncio
async def test_tool_result_serialization(executor):

    result = await executor.execute(make_call())

    message = result.to_message()

    assert message["role"] == "tool"
    assert message["tool_call_id"] == "call_1"

    content = json.loads(message["content"])

    assert content["success"] is True
    assert content["output"]["result"] == 30