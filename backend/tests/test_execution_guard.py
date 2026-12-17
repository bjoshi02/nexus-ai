import json
from unittest.mock import AsyncMock

import pytest

from backend.app.agents.agent import Agent
from backend.app.agents.execution_guard import (
    DocumentCalculationGuard,
)
from backend.app.agents.models import (
    AgentLLMResponse,
    ToolCall,
    ToolResult,
)
from backend.app.agents.response_validator import (
    AgentResponseValidator,
)
from backend.app.agents.state import (
    AgentState,
    ToolExecutionTrace,
)
from backend.app.agents.tool_registry import (
    ToolRegistry,
)
from backend.app.agents.tools.calculator import (
    CalculatorTool,
)


QUESTION = (
    "Calculate the percentage increase in annual "
    "leave entitlements from 2026 to 2027."
)


def calculator_call(
    a=24,
    b=30,
    operation="percentage_change",
    call_id="calculator_1",
):

    return ToolCall(
        id=call_id,
        name="calculator",
        arguments=json.dumps({
            "operation": operation,
            "a": a,
            "b": b,
        }),
    )


def retrieval_trace(
    year,
    value,
    iteration=1,
    success=True,
    status="answered",
):

    call = ToolCall(
        id=f"rag_{year}",
        name="search_knowledge_base",
        arguments=json.dumps({
            "question": (
                f"Annual leave entitlement in {year}"
            ),
        }),
    )

    result = ToolResult(
        tool_call_id=call.id,
        tool_name=call.name,
        success=success,
        output={
            "status": status,
            "sources": [
                {
                    "source": (
                        f"employee_leave_{year}.txt"
                    ),
                    "content": (
                        "Annual leave entitlement is "
                        f"{value} paid days; "
                        "carry-forward is limited "
                        "to 10 days.\n"
                        "This provision belongs to "
                        "the Employee Leave Policy "
                        f"effective in {year}."
                    ),
                },
            ],
        },
    )

    return ToolExecutionTrace(
        iteration=iteration,
        tool_call=call,
        tool_result=result,
        duration_ms=1.0,
    )


@pytest.fixture
def guard():
    return DocumentCalculationGuard()


@pytest.fixture
def state():

    return AgentState(
        question=QUESTION,
        iterations=2,
    )


def test_standalone_calculation_allowed(guard):

    state = AgentState(
        question="Calculate 37 multiplied by 19.",
        iterations=1,
    )

    assert guard.validate(
        calculator_call(37, 19, "multiply"),
        state,
    ) is None


def test_retrieval_allowed(guard, state):

    call = retrieval_trace(
        2026,
        24,
    ).tool_call

    assert guard.validate(call, state) is None


def test_missing_all_evidence(guard, state):

    rejection = guard.validate(
        calculator_call(),
        state,
    )

    assert rejection is not None
    assert "2026" in rejection
    assert "2027" in rejection


def test_missing_2026_evidence(guard, state):

    state.traces.append(
        retrieval_trace(2027, 30)
    )

    rejection = guard.validate(
        calculator_call(30, 0),
        state,
    )

    assert rejection is not None
    assert "2026" in rejection


def test_missing_2027_evidence(guard, state):

    state.traces.append(
        retrieval_trace(2026, 24)
    )

    rejection = guard.validate(
        calculator_call(),
        state,
    )

    assert rejection is not None
    assert "2027" in rejection


def test_correct_grounded_calculation(guard, state):

    state.traces.extend([
        retrieval_trace(2026, 24),
        retrieval_trace(2027, 30),
    ])

    assert guard.validate(
        calculator_call(),
        state,
    ) is None


@pytest.mark.parametrize(
    "a,b",
    [
        (30, 24),
        (30, 0),
        (0, 30),
        (25, 30),
        (24, 35),
    ],
)
def test_incorrect_arguments_rejected(
    guard,
    state,
    a,
    b,
):

    state.traces.extend([
        retrieval_trace(2026, 24),
        retrieval_trace(2027, 30),
    ])

    rejection = guard.validate(
        calculator_call(a, b),
        state,
    )

    assert rejection is not None
    assert "do not match" in rejection


def test_numeric_strings_supported(guard, state):

    state.traces.extend([
        retrieval_trace(2026, 24),
        retrieval_trace(2027, 30),
    ])

    assert guard.validate(
        calculator_call("24", "30"),
        state,
    ) is None


def test_same_iteration_evidence_rejected(
    guard,
    state,
):

    state.traces.extend([
        retrieval_trace(2026, 24, iteration=2),
        retrieval_trace(2027, 30, iteration=2),
    ])

    assert guard.validate(
        calculator_call(),
        state,
    ) is not None


def test_failed_retrieval_ignored(guard, state):

    state.traces.extend([
        retrieval_trace(
            2026,
            24,
            success=False,
        ),
        retrieval_trace(2027, 30),
    ])

    assert guard.validate(
        calculator_call(),
        state,
    ) is not None


def test_insufficient_context_ignored(guard, state):

    state.traces.extend([
        retrieval_trace(
            2026,
            24,
            status="insufficient_context",
        ),
        retrieval_trace(2027, 30),
    ])

    assert guard.validate(
        calculator_call(),
        state,
    ) is not None


def test_conflicting_evidence_rejected(guard, state):

    state.traces.extend([
        retrieval_trace(2026, 24),
        retrieval_trace(2026, 26),
        retrieval_trace(2027, 30),
    ])

    rejection = guard.validate(
        calculator_call(),
        state,
    )

    assert rejection is not None
    assert "ambiguous" in rejection


def test_duplicate_evidence_allowed(guard, state):

    state.traces.extend([
        retrieval_trace(2026, 24),
        retrieval_trace(2026, 24),
        retrieval_trace(2027, 30),
    ])

    assert guard.validate(
        calculator_call(),
        state,
    ) is None


@pytest.mark.parametrize(
    "name",
    [
        "text_response",
        "final_response",
        "final_answer",
        "respond_to_user",
    ],
)
def test_pseudo_tool_detection(name):

    content = json.dumps({
        "name": name,
        "parameters": {
            "text": "Hello!"
        },
    })

    assert (
        AgentResponseValidator
        .contains_simulated_tool_call(
            content,
            ["calculator"],
        )
    )


@pytest.mark.asyncio
async def test_guard_blocks_actual_execution():

    registry = ToolRegistry()
    registry.register(CalculatorTool())

    llm = AsyncMock()

    llm.generate_with_tools.side_effect = [
        AgentLLMResponse(
            tool_calls=[
                calculator_call(30, 0)
            ],
            finish_reason="tool_calls",
        ),
        AgentLLMResponse(
            content=(
                "The required policy evidence "
                "is unavailable."
            ),
            finish_reason="stop",
        ),
    ]

    agent = Agent(
        llm_service=llm,
        registry=registry,
        execution_guard=DocumentCalculationGuard(),
    )

    agent.executor.execute = AsyncMock()

    result = await agent.run(QUESTION)

    agent.executor.execute.assert_not_awaited()

    assert result.success
    assert result.total_tool_calls == 1

    trace = result.traces[0]

    assert not trace.tool_result.success
    assert trace.tool_result.output is None
    assert "Calculation rejected" in (
        trace.tool_result.error
    )

    messages = (
        llm.generate_with_tools
        .call_args_list[1]
        .kwargs["messages"]
    )

    feedback = json.loads(
        messages[-2]["content"]
    )

    assert feedback["success"] is False
    assert "Calculation rejected" in feedback["error"]