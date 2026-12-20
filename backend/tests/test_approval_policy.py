import pytest

from pydantic import BaseModel, ValidationError

from backend.app.agents.approval import (
    ApprovalAction,
    ApprovalDecision,
    ApprovalPolicy,
)

from backend.app.agents.models import ToolCall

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

    description = "Perform a simulated sensitive action"

    args_schema = SensitiveArguments

    requires_approval = True

    async def execute(self, **kwargs):

        return {
            "executed": True,
            "value": kwargs["value"],
        }


@pytest.fixture
def policy():

    registry = ToolRegistry()

    registry.register(CalculatorTool())

    registry.register(SensitiveTool())

    return ApprovalPolicy(registry)


def sensitive_call(value="example"):

    return ToolCall(
        id="sensitive_1",
        name="sensitive_action",
        arguments=f'{{"value":"{value}"}}',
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


def test_safe_tool_does_not_require_approval(policy):

    assert not policy.requires_approval(
        "calculator"
    )


def test_sensitive_tool_requires_approval(policy):

    assert policy.requires_approval(
        "sensitive_action"
    )


def test_unknown_tool(policy):

    assert not policy.requires_approval(
        "unknown_tool"
    )


def test_empty_batch(policy):

    assert policy.evaluate(
        tool_calls=[],
        iteration=1,
        thread_id="thread_1",
    ) is None


def test_safe_batch(policy):

    assert policy.evaluate(
        tool_calls=[calculator_call()],
        iteration=1,
        thread_id="thread_1",
    ) is None


def test_sensitive_batch(policy):

    request = policy.evaluate(
        tool_calls=[sensitive_call()],
        iteration=1,
        thread_id="thread_1",
    )

    assert request is not None

    assert request.protected_tools == [
        "sensitive_action"
    ]

    assert len(request.tool_calls) == 1


def test_mixed_batch(policy):

    request = policy.evaluate(
        tool_calls=[
            calculator_call(),
            sensitive_call(),
        ],
        iteration=1,
        thread_id="thread_1",
    )

    assert request is not None

    assert len(request.tool_calls) == 2

    assert request.protected_tools == [
        "sensitive_action"
    ]


def test_approval_id_is_deterministic(policy):

    first = policy.evaluate(
        [sensitive_call()], 1, "thread_1"
    )

    second = policy.evaluate(
        [sensitive_call()], 1, "thread_1"
    )

    assert first.approval_id == second.approval_id


def test_approval_id_changes_with_arguments(policy):

    first = policy.evaluate(
        [sensitive_call("original")],
        1,
        "thread_1",
    )

    second = policy.evaluate(
        [sensitive_call("modified")],
        1,
        "thread_1",
    )

    assert first.approval_id != second.approval_id


def test_approval_id_changes_with_iteration(policy):

    first = policy.evaluate(
        [sensitive_call()], 1, "thread_1"
    )

    second = policy.evaluate(
        [sensitive_call()], 2, "thread_1"
    )

    assert first.approval_id != second.approval_id


def test_approval_id_changes_with_thread(policy):

    first = policy.evaluate(
        [sensitive_call()], 1, "thread_1"
    )

    second = policy.evaluate(
        [sensitive_call()], 1, "thread_2"
    )

    assert first.approval_id != second.approval_id


def test_approve_decision():

    decision = ApprovalDecision(
        approval_id="approval_1",
        action=ApprovalAction.APPROVE,
    )

    assert decision.approved


def test_reject_decision():

    decision = ApprovalDecision(
        approval_id="approval_1",
        action=ApprovalAction.REJECT,
        reason="Action not authorized",
    )

    assert not decision.approved


def test_invalid_decision():

    with pytest.raises(ValidationError):

        ApprovalDecision(
            approval_id="approval_1",
            action="invalid",
        )


def test_unexpected_decision_fields():

    with pytest.raises(ValidationError):

        ApprovalDecision(
            approval_id="approval_1",
            action="approve",
            bypass=True,
        )