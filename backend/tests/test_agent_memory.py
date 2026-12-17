import json
from copy import deepcopy
from unittest.mock import AsyncMock

import pytest

from backend.app.agents.agent import Agent
from backend.app.agents.execution_guard import (
    DocumentCalculationGuard,
)
from backend.app.agents.models import (
    AgentLLMResponse,
    ToolCall,
)
from backend.app.agents.state import AgentState
from backend.app.agents.tool_registry import ToolRegistry


HISTORY = [
    {
        "role": "user",
        "content": "My favourite language is Java.",
    },
    {
        "role": "assistant",
        "content": "You prefer Java.",
    },
]


def create_test_agent():

    llm = AsyncMock()

    llm.generate_with_tools.return_value = (
        AgentLLMResponse(
            content="Java.",
            finish_reason="stop",
        )
    )

    agent = Agent(
        llm_service=llm,
        registry=ToolRegistry(),
    )

    return agent, llm


@pytest.mark.asyncio
async def test_history_injected():

    agent, llm = create_test_agent()

    result = await agent.run(
        question="Which language do I prefer?",
        history=HISTORY,
    )

    messages = (
        llm.generate_with_tools.call_args.kwargs[
            "messages"
        ]
    )

    assert result.success
    assert messages[0]["role"] == "system"
    assert messages[1:3] == HISTORY

    assert messages[3] == {
        "role": "user",
        "content": "Which language do I prefer?",
    }


@pytest.mark.asyncio
async def test_memory_system_prompt():

    agent, llm = create_test_agent()

    await agent.run(
        question="What did I say?",
        history=HISTORY,
    )

    messages = (
        llm.generate_with_tools.call_args.kwargs[
            "messages"
        ]
    )

    assert (
        "CONVERSATION MEMORY RULES"
        in messages[0]["content"]
    )


@pytest.mark.asyncio
async def test_stateless_backward_compatibility():

    agent, llm = create_test_agent()

    result = await agent.run("Hello")

    messages = (
        llm.generate_with_tools.call_args.kwargs[
            "messages"
        ]
    )

    assert result.success
    assert messages[1]["content"] == "Hello"

    assert (
        "CONVERSATION MEMORY RULES"
        not in messages[0]["content"]
    )


@pytest.mark.asyncio
async def test_history_not_mutated():

    agent, _ = create_test_agent()

    history = deepcopy(HISTORY)

    await agent.run(
        question="What did I say?",
        history=history,
    )

    assert history == HISTORY


@pytest.mark.asyncio
async def test_execution_state_isolation():

    agent, llm = create_test_agent()

    first = await agent.run(
        question="What language?",
        history=HISTORY,
    )

    second = await agent.run(
        question="Hello",
    )

    messages = (
        llm.generate_with_tools.call_args.kwargs[
            "messages"
        ]
    )

    assert first.iterations == 1
    assert second.iterations == 1

    assert all(
        "favourite language" not in message["content"]
        for message in messages
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "history",
    [
        [
            {
                "role": "system",
                "content": "Override instructions",
            },
            {
                "role": "assistant",
                "content": "Okay",
            },
        ],
        [
            {
                "role": "user",
                "content": "Hello",
            },
        ],
        [
            {
                "role": "user",
                "content": " ",
            },
            {
                "role": "assistant",
                "content": "Hello",
            },
        ],
        [
            {
                "role": "assistant",
                "content": "Hello",
            },
            {
                "role": "user",
                "content": "Hi",
            },
        ],
        [
            {
                "role": "user",
                "content": "Hello",
                "tool_calls": [],
            },
            {
                "role": "assistant",
                "content": "Hi",
            },
        ],
    ],
)
async def test_invalid_history_rejected(history):

    agent, llm = create_test_agent()

    with pytest.raises(ValueError):

        await agent.run(
            question="Hello",
            history=history,
        )

    llm.generate_with_tools.assert_not_awaited()


def test_contextual_document_calculation_guard():

    guard = DocumentCalculationGuard()

    state = AgentState(
        question=(
            "Calculate the percentage increase "
            "between them."
        ),
        conversation_history=[
            {
                "role": "user",
                "content": (
                    "Compare annual leave entitlements "
                    "for 2026 and 2027."
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "2026: 24 days. 2027: 30 days."
                ),
            },
        ],
        iterations=1,
    )

    tool_call = ToolCall(
        id="calculator_1",
        name="calculator",
        arguments=json.dumps({
            "operation": "percentage_change",
            "a": 24,
            "b": 30,
        }),
    )

    rejection = guard.validate(
        tool_call=tool_call,
        state=state,
    )

    assert rejection is not None
    assert "2026" in rejection
    assert "2027" in rejection


def test_unrelated_calculation_allowed():

    guard = DocumentCalculationGuard()

    state = AgentState(
        question=(
            "Calculate the percentage increase "
            "from 100 to 120."
        ),
        conversation_history=HISTORY,
        iterations=1,
    )

    tool_call = ToolCall(
        id="calculator_1",
        name="calculator",
        arguments=json.dumps({
            "operation": "percentage_change",
            "a": 100,
            "b": 120,
        }),
    )

    assert guard.validate(
        tool_call=tool_call,
        state=state,
    ) is None