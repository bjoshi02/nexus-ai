from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from backend.app.agents.approval import (
    ApprovalDecision,
    ApprovalPolicy,
)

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


class ApprovalNode:

    def __init__(
        self,
        policy: ApprovalPolicy,
    ):

        self.policy = policy

    def evaluate(
        self,
        graph_state: AgentGraphState,
        config: RunnableConfig,
    ):

        state = AgentState.model_validate(
            graph_state["agent"]
        )

        response = AgentLLMResponse.model_validate(
            graph_state["response"]
        )

        return self.policy.evaluate(
            tool_calls=response.tool_calls,
            iteration=state.iterations,
            thread_id=config["configurable"]["thread_id"],
        )

    def request_approval(
        self,
        graph_state: AgentGraphState,
        config: RunnableConfig,
    ) -> dict:

        request = self.evaluate(
            graph_state,
            config,
        )

        if request is None:

            return {
                "approval_decision": None,
            }

        # No external side effects before interrupt.
        raw_decision = interrupt(
            request.model_dump(mode="json")
        )

        decision = ApprovalDecision.model_validate(
            raw_decision
        )

        if decision.approval_id != request.approval_id:

            raise ValueError(
                "Approval ID does not match pending request"
            )

        if not decision.approved:

            state = AgentState.model_validate(
                graph_state["agent"]
            )

            state.status = AgentStatus.REJECTED

            state.error = (
                "Tool batch rejected by human reviewer"
            )

            state.final_answer = (
                "The requested action was not performed "
                "because approval was rejected."
            )

            return {
                "agent": state.model_dump(mode="json"),
                "response": None,
                "approval_decision": (
                    decision.model_dump(mode="json")
                ),
            }

        return {
            "approval_decision": (
                decision.model_dump(mode="json")
            ),
        }