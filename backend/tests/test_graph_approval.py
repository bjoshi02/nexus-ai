import pytest

from unittest.mock import AsyncMock

from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from backend.app.agents.approval import (
    ApprovalAction,
    ApprovalDecision,
)

from backend.app.agents.graph.graph_agent import (
    GraphAgent,
)

from backend.app.agents.models import (
    AgentLLMResponse,
    ToolCall,
)

from backend.app.agents.state import AgentStatus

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

    description = "Simulated protected action"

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


def sensitive_call():

    return ToolCall(
        id="sensitive_1",
        name="sensitive_action",
        arguments='{"value":"example"}',
    )


def calculator_call():

    return ToolCall(
        id="calculator_1",
        name="calculator",
        arguments=(
            '{"operation":"multiply",'
            '"a":12,"b":8}'
        ),
    )


def create_agent(
    responses,
    saver=None,
    checkpointing=True,
):

    service = AsyncMock()

    service.generate_with_tools.side_effect = responses

    registry = ToolRegistry()

    tool = SensitiveTool()

    registry.register(tool)

    registry.register(CalculatorTool())

    checkpointer = None

    if checkpointing:

        checkpointer = (
            saver if saver is not None
            else InMemorySaver()
        )

    agent = GraphAgent(
        llm_service=service,
        registry=registry,
        checkpointer=checkpointer,
    )

    return agent, tool, service


def decision_for(
    result,
    action=ApprovalAction.APPROVE,
):

    return ApprovalDecision(
        approval_id=(
            result.approval_request.approval_id
        ),
        action=action,
    )


@pytest.mark.asyncio
async def test_safe_tool_does_not_interrupt():

    agent, tool, _ = create_agent([
        AgentLLMResponse(
            tool_calls=[calculator_call()]
        ),
        AgentLLMResponse(
            content="The result is 96."
        ),
    ])

    result = await agent.run(
        "Multiply 12 by 8"
    )

    assert result.success

    assert result.approval_request is None

    assert result.total_tool_calls == 1

    assert tool.execution_count == 0


@pytest.mark.asyncio
async def test_protected_tool_interrupts():

    agent, tool, service = create_agent([
        AgentLLMResponse(
            tool_calls=[sensitive_call()]
        ),
    ])

    result = await agent.run(
        "Perform sensitive action"
    )

    assert (
        result.status
        == AgentStatus.AWAITING_APPROVAL
    )

    assert result.approval_request is not None

    assert result.total_tool_calls == 0

    assert tool.execution_count == 0

    service.generate_with_tools.assert_awaited_once()

    snapshot = await agent.get_checkpoint(
        result.thread_id
    )

    assert snapshot.next == ("approval",)


@pytest.mark.asyncio
async def test_approved_execution_resumes():

    agent, tool, _ = create_agent([
        AgentLLMResponse(
            tool_calls=[sensitive_call()]
        ),
        AgentLLMResponse(
            content="The action was completed."
        ),
    ])

    pending = await agent.run(
        "Perform sensitive action"
    )

    result = await agent.resume(
        pending.thread_id,
        decision_for(pending),
    )

    assert result.success

    assert result.thread_id == pending.thread_id

    assert result.approval_request is None

    assert result.total_tool_calls == 1

    assert tool.execution_count == 1


@pytest.mark.asyncio
async def test_rejected_execution():

    agent, tool, service = create_agent([
        AgentLLMResponse(
            tool_calls=[sensitive_call()]
        ),
    ])

    pending = await agent.run(
        "Perform sensitive action"
    )

    result = await agent.resume(
        pending.thread_id,
        decision_for(
            pending,
            ApprovalAction.REJECT,
        ),
    )

    assert result.status == AgentStatus.REJECTED

    assert result.total_tool_calls == 0

    assert tool.execution_count == 0

    service.generate_with_tools.assert_awaited_once()


@pytest.mark.asyncio
async def test_resume_without_decision_blocked():

    agent, tool, _ = create_agent([
        AgentLLMResponse(
            tool_calls=[sensitive_call()]
        ),
    ])

    pending = await agent.run(
        "Perform sensitive action"
    )

    with pytest.raises(
        ValueError,
        match="Human approval decision is required",
    ):

        await agent.resume(
            pending.thread_id
        )

    assert tool.execution_count == 0


@pytest.mark.asyncio
async def test_wrong_approval_id_blocked():

    agent, tool, _ = create_agent([
        AgentLLMResponse(
            tool_calls=[sensitive_call()]
        ),
    ])

    pending = await agent.run(
        "Perform sensitive action"
    )

    with pytest.raises(
        ValueError,
        match="Approval ID does not match",
    ):

        await agent.resume(
            pending.thread_id,
            ApprovalDecision(
                approval_id="incorrect_id",
                action=ApprovalAction.APPROVE,
            ),
        )

    assert tool.execution_count == 0

    assert await agent.get_pending_approval(
        pending.thread_id
    ) is not None


@pytest.mark.asyncio
async def test_mixed_batch_waits_for_approval():

    agent, tool, _ = create_agent([
        AgentLLMResponse(
            tool_calls=[
                calculator_call(),
                sensitive_call(),
            ]
        ),
        AgentLLMResponse(
            content="Both actions completed."
        ),
    ])

    pending = await agent.run(
        "Perform both actions"
    )

    assert (
        pending.status
        == AgentStatus.AWAITING_APPROVAL
    )

    assert pending.total_tool_calls == 0

    assert tool.execution_count == 0

    assert len(
        pending.approval_request.tool_calls
    ) == 2

    result = await agent.resume(
        pending.thread_id,
        decision_for(pending),
    )

    assert result.success

    assert result.total_tool_calls == 2

    assert tool.execution_count == 1


@pytest.mark.asyncio
async def test_mixed_batch_rejection():

    agent, tool, _ = create_agent([
        AgentLLMResponse(
            tool_calls=[
                calculator_call(),
                sensitive_call(),
            ]
        ),
    ])

    pending = await agent.run(
        "Perform both actions"
    )

    result = await agent.resume(
        pending.thread_id,
        decision_for(
            pending,
            ApprovalAction.REJECT,
        ),
    )

    assert result.status == AgentStatus.REJECTED

    assert result.total_tool_calls == 0

    assert tool.execution_count == 0


@pytest.mark.asyncio
async def test_protected_tool_without_checkpointer():

    agent, tool, _ = create_agent(
        [
            AgentLLMResponse(
                tool_calls=[sensitive_call()]
            ),
        ],
        checkpointing=False,
    )

    result = await agent.run(
        "Perform sensitive action"
    )

    assert result.status == AgentStatus.FAILED

    assert tool.execution_count == 0


@pytest.mark.asyncio
async def test_approval_survives_agent_recreation():

    saver = InMemorySaver()

    first_agent, first_tool, _ = create_agent(
        [
            AgentLLMResponse(
                tool_calls=[sensitive_call()]
            ),
        ],
        saver=saver,
    )

    pending = await first_agent.run(
        "Perform sensitive action"
    )

    assert first_tool.execution_count == 0

    second_agent, second_tool, service = create_agent(
        [
            AgentLLMResponse(
                content="Action completed."
            ),
        ],
        saver=saver,
    )

    result = await second_agent.resume(
        pending.thread_id,
        decision_for(pending),
    )

    assert result.success

    assert result.total_tool_calls == 1

    assert second_tool.execution_count == 1

    service.generate_with_tools.assert_awaited_once()


@pytest.mark.asyncio
async def test_completed_approval_cannot_be_resumed():

    agent, tool, _ = create_agent([
        AgentLLMResponse(
            tool_calls=[sensitive_call()]
        ),
        AgentLLMResponse(
            content="Action completed."
        ),
    ])

    pending = await agent.run(
        "Perform sensitive action"
    )

    decision = decision_for(pending)

    await agent.resume(
        pending.thread_id,
        decision,
    )

    with pytest.raises(
        ValueError,
        match="Execution thread is not resumable",
    ):

        await agent.resume(
            pending.thread_id,
            decision,
        )

    assert tool.execution_count == 1


@pytest.mark.asyncio
async def test_approval_isolation_between_threads():

    agent, tool, _ = create_agent([
        AgentLLMResponse(
            tool_calls=[sensitive_call()]
        ),
        AgentLLMResponse(
            tool_calls=[sensitive_call()]
        ),
        AgentLLMResponse(
            content="Action completed."
        ),
    ])

    first = await agent.run(
        "Perform first action"
    )

    second = await agent.run(
        "Perform second action"
    )

    assert (
        first.approval_request.approval_id
        != second.approval_request.approval_id
    )

    with pytest.raises(ValueError):

        await agent.resume(
            second.thread_id,
            decision_for(first),
        )

    result = await agent.resume(
        first.thread_id,
        decision_for(first),
    )

    assert result.success

    assert tool.execution_count == 1

    assert await agent.get_pending_approval(
        second.thread_id
    ) is not None


@pytest.mark.asyncio
async def test_second_batch_requires_new_approval():

    agent, tool, _ = create_agent([
        AgentLLMResponse(
            tool_calls=[sensitive_call()]
        ),
        AgentLLMResponse(
            tool_calls=[
                ToolCall(
                    id="sensitive_2",
                    name="sensitive_action",
                    arguments='{"value":"second"}',
                )
            ]
        ),
        AgentLLMResponse(
            content="Both actions completed."
        ),
    ])

    first = await agent.run(
        "Perform two sensitive actions"
    )

    second = await agent.resume(
        first.thread_id,
        decision_for(first),
    )

    assert (
        second.status
        == AgentStatus.AWAITING_APPROVAL
    )

    assert second.thread_id == first.thread_id

    assert second.total_tool_calls == 1

    assert tool.execution_count == 1

    assert (
        first.approval_request.approval_id
        != second.approval_request.approval_id
    )

    result = await agent.resume(
        second.thread_id,
        decision_for(second),
    )

    assert result.success

    assert result.total_tool_calls == 2

    assert tool.execution_count == 2