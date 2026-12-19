import logging

from contextvars import ContextVar
from time import perf_counter
from uuid import uuid4

from langgraph.checkpoint.base import BaseCheckpointSaver

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from backend.app.agents.agent import Agent

from backend.app.agents.state import (
    AgentResult,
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


class GraphAgentResult(AgentResult):

    thread_id: str


class GraphAgent(Agent):

    def __init__(
        self,
        *args,
        checkpointer: BaseCheckpointSaver | None = None,
        **kwargs,
    ):

        super().__init__(*args, **kwargs)

        self.checkpointer = checkpointer

        self._thread_id: ContextVar[str | None] = ContextVar(
            "graph_agent_thread_id",
            default=None,
        )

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

        return builder.compile(
            checkpointer=self.checkpointer,
        )

    def _graph_config(
        self,
        thread_id: str,
    ) -> dict:

        return {
            "configurable": {
                "thread_id": thread_id,
            },
            "recursion_limit": (
                2 * self.config.max_iterations + 5
            ),
        }

    async def run(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> GraphAgentResult:

        thread_id = str(uuid4())

        token = self._thread_id.set(thread_id)

        try:

            logger.info(
                "Graph execution started | Thread: %s",
                thread_id,
            )

            result = await super().run(
                question=question,
                history=history,
            )

            return GraphAgentResult(
                **result.model_dump(),
                thread_id=thread_id,
            )

        finally:

            self._thread_id.reset(token)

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

    async def _stream_execution(
        self,
        state: AgentState,
        graph_input: AgentGraphState | None,
        thread_id: str,
    ) -> None:

        config = self._graph_config(thread_id)

        options = {}

        if self.checkpointer is not None:
            options["durability"] = "sync"

        async for snapshot in self.graph.astream(
            graph_input,
            config=config,
            stream_mode="values",
            **options,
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

    async def _execution_loop(
        self,
        state: AgentState,
    ) -> None:

        thread_id = self._thread_id.get()

        if thread_id is None:

            raise RuntimeError(
                "Graph execution thread is missing"
            )

        initial_state = initialize_graph_state(state)

        try:

            await self._stream_execution(
                state=state,
                graph_input=initial_state,
                thread_id=thread_id,
            )

        except Exception:

            logger.exception(
                "Graph execution failed | "
                "Thread: %s | Iteration: %d",
                thread_id,
                state.iterations,
            )

            state.status = AgentStatus.FAILED
            state.final_answer = None

            state.error = (
                "Agent execution failed unexpectedly"
            )

    async def get_checkpoint(
        self,
        thread_id: str,
    ):

        if self.checkpointer is None:

            raise RuntimeError(
                "Checkpointing is not enabled"
            )

        snapshot = await self.graph.aget_state(
            self._graph_config(thread_id)
        )

        if not snapshot.values:

            raise LookupError(
                "Execution thread not found"
            )

        return snapshot

    async def resume(
        self,
        thread_id: str,
    ) -> GraphAgentResult:

        snapshot = await self.get_checkpoint(
            thread_id
        )

        state = AgentState.model_validate(
            snapshot.values["agent"]
        )

        if (
            state.status != AgentStatus.RUNNING
            or not snapshot.next
        ):

            raise ValueError(
                "Execution thread is not resumable"
            )

        start_time = perf_counter()

        await self._stream_execution(
            state=state,
            graph_input=None,
            thread_id=thread_id,
        )

        return GraphAgentResult(
            question=state.question,
            answer=state.final_answer,
            status=state.status,
            iterations=state.iterations,
            total_tool_calls=state.total_tool_calls,
            correction_retries=state.correction_retries,
            reliability=state.reliability,
            traces=state.traces,
            duration_ms=(
                perf_counter() - start_time
            ) * 1000,
            llm_duration_ms=state.llm_duration_ms,
            tool_duration_ms=sum(
                trace.duration_ms
                for trace in state.traces
            ),
            tool_wall_duration_ms=(
                state.tool_wall_duration_ms
            ),
            error=state.error,
            thread_id=thread_id,
        )