import asyncio

from unittest.mock import AsyncMock

import pytest

from langgraph.checkpoint.memory import InMemorySaver

from backend.app.agents.graph.graph_agent import (
    GraphAgent,
)

from backend.app.agents.graph.state import (
    initialize_graph_state,
)

from backend.app.agents.models import (
    AgentLLMResponse,
    ToolCall,
)

from backend.app.agents.state import (
    AgentState,
    AgentStatus,
)

from backend.app.agents.tool_registry import (
    ToolRegistry,
)

from backend.app.agents.tools.calculator import (
    CalculatorTool,
)


def create_agent(
    responses,
    checkpointer=None,
):

    service = AsyncMock()

    service.generate_with_tools.side_effect = (
        responses
    )

    registry = ToolRegistry()

    registry.register(CalculatorTool())

    agent = GraphAgent(
        llm_service=service,
        registry=registry,
        checkpointer=checkpointer,
    )

    return agent, service


@pytest.mark.asyncio
async def test_backward_compatibility():

    agent, _ = create_agent([
        AgentLLMResponse(content="Hello!")
    ])

    result = await agent.run("Hello")

    assert result.success
    assert result.answer == "Hello!"
    assert result.thread_id


@pytest.mark.asyncio
async def test_completed_execution_checkpoint():

    agent, _ = create_agent(
        responses=[
            AgentLLMResponse(content="Hello!")
        ],
        checkpointer=InMemorySaver(),
    )

    result = await agent.run("Hello")

    snapshot = await agent.get_checkpoint(
        result.thread_id
    )

    state = AgentState.model_validate(
        snapshot.values["agent"]
    )

    assert result.success
    assert state.status == AgentStatus.COMPLETED
    assert state.final_answer == "Hello!"
    assert state.iterations == 1
    assert not snapshot.next


@pytest.mark.asyncio
async def test_thread_isolation():

    agent, _ = create_agent(
        responses=[
            AgentLLMResponse(content="First answer"),
            AgentLLMResponse(content="Second answer"),
        ],
        checkpointer=InMemorySaver(),
    )

    first = await agent.run("First question")
    second = await agent.run("Second question")

    assert first.thread_id != second.thread_id

    first_snapshot = await agent.get_checkpoint(
        first.thread_id
    )

    second_snapshot = await agent.get_checkpoint(
        second.thread_id
    )

    assert (
        first_snapshot.values["agent"]["question"]
        == "First question"
    )

    assert (
        second_snapshot.values["agent"]["question"]
        == "Second question"
    )

    assert (
        first_snapshot.values["agent"]["final_answer"]
        == "First answer"
    )

    assert (
        second_snapshot.values["agent"]["final_answer"]
        == "Second answer"
    )


@pytest.mark.asyncio
async def test_concurrent_thread_isolation():

    agent, service = create_agent(
        responses=[],
        checkpointer=InMemorySaver(),
    )

    async def generate(messages, **kwargs):

        question = messages[-1]["content"]

        await asyncio.sleep(0.01)

        return AgentLLMResponse(
            content=f"Answer to {question}"
        )

    service.generate_with_tools.side_effect = generate

    first, second = await asyncio.gather(
        agent.run("First"),
        agent.run("Second"),
    )

    assert first.thread_id != second.thread_id

    for result in (first, second):

        snapshot = await agent.get_checkpoint(
            result.thread_id
        )

        assert (
            snapshot.values["agent"]["question"]
            == result.question
        )

        assert (
            snapshot.values["agent"]["final_answer"]
            == result.answer
        )


@pytest.mark.asyncio
async def test_checkpoint_history():

    agent, _ = create_agent(
        responses=[
            AgentLLMResponse(content="Hello!")
        ],
        checkpointer=InMemorySaver(),
    )

    result = await agent.run("Hello")

    history = [
        snapshot
        async for snapshot in
        agent.graph.aget_state_history(
            agent._graph_config(result.thread_id)
        )
    ]

    assert len(history) >= 3

    assert (
        history[0].values["agent"]["status"]
        == AgentStatus.COMPLETED.value
    )


@pytest.mark.asyncio
async def test_unknown_thread():

    agent, _ = create_agent(
        responses=[],
        checkpointer=InMemorySaver(),
    )

    with pytest.raises(
        LookupError,
        match="Execution thread not found",
    ):

        await agent.get_checkpoint(
            "unknown-thread"
        )


@pytest.mark.asyncio
async def test_checkpointing_disabled():

    agent, _ = create_agent(
        responses=[]
    )

    with pytest.raises(
        RuntimeError,
        match="Checkpointing is not enabled",
    ):

        await agent.get_checkpoint("test")


@pytest.mark.asyncio
async def test_completed_thread_cannot_resume():

    agent, _ = create_agent(
        responses=[
            AgentLLMResponse(content="Hello!")
        ],
        checkpointer=InMemorySaver(),
    )

    result = await agent.run("Hello")

    with pytest.raises(
        ValueError,
        match="not resumable",
    ):

        await agent.resume(result.thread_id)


@pytest.mark.asyncio
async def test_resume_after_tool_execution():

    saver = InMemorySaver()

    agent, service = create_agent(
        responses=[
            AgentLLMResponse(
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="calculator",
                        arguments=(
                            '{"operation":"multiply",'
                            '"a":12,"b":8}'
                        ),
                    )
                ]
            )
        ],
        checkpointer=saver,
    )

    question = "Multiply 12 by 8"

    state = AgentState(
        question=question,
        messages=[
            {
                "role": "system",
                "content": agent.system_prompt,
            },
            {
                "role": "user",
                "content": question,
            },
        ],
    )

    thread_id = "recovery-test"

    await agent.graph.ainvoke(
        initialize_graph_state(state),
        config=agent._graph_config(thread_id),
        interrupt_after=["execute_tools"],
        durability="sync",
    )

    snapshot = await agent.get_checkpoint(
        thread_id
    )

    assert snapshot.next == ("reason",)

    assert (
        snapshot.values["agent"]["total_tool_calls"]
        == 1
    )

    assert (
        snapshot.values["agent"]["traces"][0]
        ["tool_result"]["output"]["result"]
        == 96
    )

    service.generate_with_tools.assert_awaited_once()

    # Simulate creating a new agent instance
    # after an interruption.

    recovered_agent, recovered_service = create_agent(
        responses=[
            AgentLLMResponse(
                content="The result is 96."
            )
        ],
        checkpointer=saver,
    )

    result = await recovered_agent.resume(
        thread_id
    )

    assert result.success
    assert result.answer == "The result is 96."
    assert result.thread_id == thread_id
    assert result.iterations == 2
    assert result.total_tool_calls == 1
    assert len(result.traces) == 1

    recovered_service.generate_with_tools \
        .assert_awaited_once()

    messages = (
        recovered_service.generate_with_tools
        .await_args.kwargs["messages"]
    )

    assert any(
        message["role"] == "tool"
        and message["tool_call_id"] == "call_1"
        for message in messages
    )