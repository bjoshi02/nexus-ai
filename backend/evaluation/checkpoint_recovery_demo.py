import argparse
import asyncio

from unittest.mock import AsyncMock
from uuid import uuid4

from backend.app.agents.graph.checkpoint import (
    checkpoint_manager,
)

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


QUESTION = "Multiply 12 by 8"


def create_demo_agent(responses):

    service = AsyncMock()

    service.generate_with_tools.side_effect = responses

    registry = ToolRegistry()

    registry.register(CalculatorTool())

    agent = GraphAgent(
        llm_service=service,
        registry=registry,
        checkpointer=checkpoint_manager.saver,
    )

    return agent, service


async def start_execution(thread_id: str):

    agent, service = create_demo_agent([
        AgentLLMResponse(
            tool_calls=[
                ToolCall(
                    id="recovery_calculation",
                    name="calculator",
                    arguments=(
                        '{"operation":"multiply",'
                        '"a":12,"b":8}'
                    ),
                )
            ]
        )
    ])

    state = AgentState(
        question=QUESTION,
        messages=[
            {
                "role": "system",
                "content": agent.system_prompt,
            },
            {
                "role": "user",
                "content": QUESTION,
            },
        ],
    )

    await agent.graph.ainvoke(
        initialize_graph_state(state),
        config=agent._graph_config(thread_id),
        interrupt_after=["execute_tools"],
        durability="sync",
    )

    snapshot = await agent.get_checkpoint(thread_id)

    saved_state = AgentState.model_validate(
        snapshot.values["agent"]
    )

    assert saved_state.status == AgentStatus.RUNNING
    assert saved_state.total_tool_calls == 1
    assert len(saved_state.traces) == 1
    assert snapshot.next == ("reason",)

    tool_result = saved_state.traces[0].tool_result

    assert tool_result.success
    assert tool_result.output["result"] == 96

    service.generate_with_tools.assert_awaited_once()

    print("\nEXECUTION INTERRUPTED")
    print("-" * 50)
    print("Thread ID:", thread_id)
    print("Status:", saved_state.status.value)
    print("Iterations:", saved_state.iterations)
    print("Tool calls:", saved_state.total_tool_calls)
    print("Tool result:", tool_result.output)
    print("Pending nodes:", snapshot.next)

    print("\nCheckpoint persisted successfully.")
    print("The current Python process will now exit.")

    print("\nResume using:")
    print(
        "python -m "
        "backend.evaluation.checkpoint_recovery_demo "
        f"resume --thread-id {thread_id}"
    )


async def resume_execution(thread_id: str):

    agent, service = create_demo_agent([
        AgentLLMResponse(
            content="The result is 96."
        )
    ])

    snapshot = await agent.get_checkpoint(thread_id)

    saved_state = AgentState.model_validate(
        snapshot.values["agent"]
    )

    assert saved_state.status == AgentStatus.RUNNING
    assert saved_state.total_tool_calls == 1
    assert snapshot.next == ("reason",)

    print("\nRECOVERED CHECKPOINT")
    print("-" * 50)
    print("Thread ID:", thread_id)
    print("Question:", saved_state.question)
    print("Previous iterations:", saved_state.iterations)
    print("Previous tool calls:", saved_state.total_tool_calls)
    print("Pending nodes:", snapshot.next)

    result = await agent.resume(thread_id)

    assert result.success
    assert result.answer == "The result is 96."
    assert result.thread_id == thread_id
    assert result.iterations == 2
    assert result.total_tool_calls == 1
    assert len(result.traces) == 1

    service.generate_with_tools.assert_awaited_once()

    messages = (
        service.generate_with_tools
        .await_args.kwargs["messages"]
    )

    assert any(
        message["role"] == "tool"
        and message["tool_call_id"] == "recovery_calculation"
        for message in messages
    )

    final_snapshot = await agent.get_checkpoint(thread_id)

    assert not final_snapshot.next

    assert (
        final_snapshot.values["agent"]["status"]
        == AgentStatus.COMPLETED.value
    )

    print("\nRECOVERY COMPLETED")
    print("-" * 50)
    print("Thread ID:", result.thread_id)
    print("Status:", result.status.value)
    print("Answer:", result.answer)
    print("Iterations:", result.iterations)
    print("Total tool calls:", result.total_tool_calls)
    print("Pending nodes:", final_snapshot.next)

    print("\nSUCCESS: Durable execution recovery verified.")
    print("Previously completed tool was not re-executed.")


async def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=["start", "resume"],
    )

    parser.add_argument(
        "--thread-id",
        default=None,
    )

    args = parser.parse_args()

    if args.mode == "resume" and not args.thread_id:
        parser.error("--thread-id is required for resume")

    thread_id = args.thread_id or str(uuid4())

    try:

        await checkpoint_manager.connect()

        if args.mode == "start":
            await start_execution(thread_id)
        else:
            await resume_execution(thread_id)

    finally:
        await checkpoint_manager.close()


if __name__ == "__main__":
    asyncio.run(main())