import asyncio

import pytest

from pydantic import BaseModel

from backend.app.agents.approval.authorization import (
    authorize_tool_calls,
    is_tool_authorized,
)

from backend.app.agents.models import ToolCall

from backend.app.agents.tool_executor import (
    ToolExecutor,
)

from backend.app.agents.tool_registry import (
    ToolRegistry,
)

from backend.app.agents.tools.base import BaseTool

from backend.app.agents.tools.calculator import (
    CalculatorTool,
)


class SensitiveArguments(BaseModel):

    value: str


class SensitiveTool(BaseTool):

    name = "sensitive_action"

    description = "Simulated sensitive action"

    args_schema = SensitiveArguments

    requires_approval = True

    def __init__(self):

        self.execution_count = 0

    async def execute(self, **kwargs):

        self.execution_count += 1

        return {
            "executed": True,
            "value": kwargs["value"],
        }


@pytest.fixture
def setup():

    registry = ToolRegistry()

    sensitive_tool = SensitiveTool()

    registry.register(sensitive_tool)

    registry.register(CalculatorTool())

    executor = ToolExecutor(registry)

    return executor, sensitive_tool


def make_call(
    call_id="call_1",
    value="original",
):

    return ToolCall(
        id=call_id,
        name="sensitive_action",
        arguments=f'{{"value":"{value}"}}',
    )


@pytest.mark.asyncio
async def test_safe_tool_without_approval(setup):

    executor, _ = setup

    result = await executor.execute(
        ToolCall(
            id="calculator_1",
            name="calculator",
            arguments=(
                '{"operation":"multiply",'
                '"a":12,"b":8}'
            ),
        )
    )

    assert result.success

    assert result.output["result"] == 96


@pytest.mark.asyncio
async def test_protected_tool_blocked(setup):

    executor, tool = setup

    result = await executor.execute(
        make_call()
    )

    assert not result.success

    assert result.error == "Human approval required"

    assert tool.execution_count == 0


@pytest.mark.asyncio
async def test_authorized_tool_executes(setup):

    executor, tool = setup

    call = make_call()

    with authorize_tool_calls([call]):

        result = await executor.execute(call)

    assert result.success

    assert tool.execution_count == 1


@pytest.mark.asyncio
async def test_modified_arguments_blocked(setup):

    executor, tool = setup

    original = make_call()

    modified = make_call(value="modified")

    with authorize_tool_calls([original]):

        result = await executor.execute(
            modified
        )

    assert not result.success

    assert tool.execution_count == 0


@pytest.mark.asyncio
async def test_different_call_id_blocked(setup):

    executor, tool = setup

    original = make_call()

    different = make_call(call_id="call_2")

    with authorize_tool_calls([original]):

        result = await executor.execute(
            different
        )

    assert not result.success

    assert tool.execution_count == 0


def test_different_tool_name_not_authorized():

    original = make_call()

    modified = original.model_copy(
        update={"name": "another_tool"}
    )

    with authorize_tool_calls([original]):

        assert not is_tool_authorized(modified)


@pytest.mark.asyncio
async def test_authorization_reset(setup):

    executor, tool = setup

    call = make_call()

    with authorize_tool_calls([call]):

        first = await executor.execute(call)

    second = await executor.execute(call)

    assert first.success

    assert not second.success

    assert tool.execution_count == 1


def test_authorization_reset_on_exception():

    call = make_call()

    with pytest.raises(RuntimeError):

        with authorize_tool_calls([call]):

            assert is_tool_authorized(call)

            raise RuntimeError("Test failure")

    assert not is_tool_authorized(call)


def test_nested_authorization_context():

    first = make_call(call_id="call_1")

    second = make_call(call_id="call_2")

    with authorize_tool_calls([first]):

        assert is_tool_authorized(first)

        with authorize_tool_calls([second]):

            assert is_tool_authorized(second)

            assert not is_tool_authorized(first)

        assert is_tool_authorized(first)

        assert not is_tool_authorized(second)

    assert not is_tool_authorized(first)

    assert not is_tool_authorized(second)


@pytest.mark.asyncio
async def test_concurrent_authorization_isolation(setup):

    executor, tool = setup

    call = make_call()

    authorized_ready = asyncio.Event()

    unauthorized_finished = asyncio.Event()

    async def authorized_execution():

        with authorize_tool_calls([call]):

            authorized_ready.set()

            await unauthorized_finished.wait()

            return await executor.execute(call)

    async def unauthorized_execution():

        await authorized_ready.wait()

        try:

            return await executor.execute(call)

        finally:

            unauthorized_finished.set()

    approved, denied = await asyncio.gather(
        authorized_execution(),
        unauthorized_execution(),
    )

    assert approved.success

    assert not denied.success

    assert tool.execution_count == 1


@pytest.mark.asyncio
async def test_parallel_child_tasks_inherit_authorization(
    setup,
):

    executor, tool = setup

    first = make_call(call_id="call_1")

    second = make_call(call_id="call_2")

    with authorize_tool_calls([first, second]):

        results = await asyncio.gather(
            executor.execute(first),
            executor.execute(second),
        )

    assert all(
        result.success
        for result in results
    )

    assert tool.execution_count == 2