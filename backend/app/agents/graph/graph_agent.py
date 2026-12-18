
import logging

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from backend.app.agents.agent import Agent

from backend.app.agents.state import (
    AgentState,
    AgentStatus,
)

from backend.app.agents.graph.state import (
    AgentGraphState,
    initialize_graph_state,
)

from backend.app.agents.graph.nodes import (
    AgentGraphNodes,
)

from backend.app.agents.graph.routing import (
    route_after_reasoning,
    route_after_processing,
)


logger = logging.getLogger(__name__)


class GraphAgent(Agent):

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.nodes = AgentGraphNodes(self)

        self.graph = self._build_graph()

    def _build_graph(self):

        builder = StateGraph(AgentGraphState)

        builder.add_node(
            "reason",
            self.nodes.reason,
        )

        builder.add_node(
            "execute_tools",
            self.nodes.execute_tools,
        )

        builder.add_node(
            "validate_answer",
            self.nodes.validate_answer,
        )

        builder.add_edge(
            START,
            "reason",
        )

        builder.add_conditional_edges(
            "reason",
            route_after_reasoning,
            {
                "execute_tools": "execute_tools",
                "validate_answer": "validate_answer",
                "end": END,
            },
        )

        builder.add_conditional_edges(
            "execute_tools",
            route_after_processing,
            {
                "reason": "reason",
                "end": END,
            },
        )

        builder.add_conditional_edges(
            "validate_answer",
            route_after_processing,
            {
                "reason": "reason",
                "end": END,
            },
        )

        return builder.compile()

    @staticmethod
    def _synchronize_state(
        state: AgentState,
        graph_state: AgentGraphState,
    ) -> None:

        updated_state = AgentState.model_validate(
            graph_state["agent"]
        )

        for field in AgentState.model_fields:

            setattr(
                state,
                field,
                getattr(updated_state, field),
            )

    async def _execution_loop(
        self,
        state: AgentState,
    ) -> None:

        initial_state = initialize_graph_state(
            state
        )

        try:

            async for snapshot in self.graph.astream(
                initial_state,
                config={
                    "recursion_limit": (
                        2 * self.config.max_iterations + 5
                    ),
                },
                stream_mode="values",
            ):

                self._synchronize_state(
                    state=state,
                    graph_state=snapshot,
                )

            if state.status == AgentStatus.RUNNING:

                state.status = AgentStatus.FAILED
                state.final_answer = None
                state.error = (
                    "Graph terminated without a final status"
                )

        except Exception:

            logger.exception(
                "Graph execution failed | Iteration: %d",
                state.iterations,
            )

            state.status = AgentStatus.FAILED
            state.final_answer = None
            state.error = "Agent execution failed unexpectedly"
