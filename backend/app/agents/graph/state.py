from typing import Any, TypedDict

from backend.app.agents.state import AgentState


class AgentGraphState(TypedDict):

    agent: dict[str, Any]

    response: dict[str, Any] | None

    successful_signatures: list[tuple[str, str]]

    consecutive_retries: int

    approval_decision: dict[str, Any] | None


def initialize_graph_state(
    state: AgentState,
) -> AgentGraphState:

    return {
        "agent": state.model_dump(mode="json"),
        "response": None,
        "successful_signatures": [],
        "consecutive_retries": 0,
        "approval_decision": None,
    }