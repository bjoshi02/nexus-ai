from typing import Literal

from backend.app.agents.graph.state import (
    AgentGraphState,
)

from backend.app.agents.models import (
    AgentLLMResponse,
)

from backend.app.agents.state import (
    AgentState,
    AgentStatus,
)


def route_after_reasoning(
    graph_state: AgentGraphState,
) -> Literal[
    "approval",
    "validate_answer",
    "end",
]:

    state = AgentState.model_validate(
        graph_state["agent"]
    )

    if state.status != AgentStatus.RUNNING:

        return "end"

    response = AgentLLMResponse.model_validate(
        graph_state["response"]
    )

    if response.has_tool_calls:

        return "approval"

    return "validate_answer"


def route_after_approval(
    graph_state: AgentGraphState,
) -> Literal["execute_tools", "end"]:

    state = AgentState.model_validate(
        graph_state["agent"]
    )

    if state.status == AgentStatus.RUNNING:

        return "execute_tools"

    return "end"


def route_after_processing(
    graph_state: AgentGraphState,
) -> Literal["reason", "end"]:

    state = AgentState.model_validate(
        graph_state["agent"]
    )

    if state.status == AgentStatus.RUNNING:

        return "reason"

    return "end"