import logging

from contextvars import ContextVar
from time import perf_counter
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command

from backend.app.agents.agent import Agent

from backend.app.agents.approval import (
    ApprovalDecision,
    ApprovalPolicy,
    ApprovalRequest,
)

from backend.app.agents.approval.authorization import (
    authorize_tool_calls,
)

from backend.app.agents.state import (
    AgentResult,
    AgentState,
    AgentStatus,
)

from backend.app.agents.models import (
    AgentLLMResponse,
)

from backend.app.agents.graph.state import (
    AgentGraphState,
    initialize_graph_state,
)

from backend.app.agents.graph.nodes import (
    AgentGraphNodes,
)

from backend.app.agents.graph.approval_node import (
    ApprovalNode,
)

from backend.app.agents.graph.routing import (
    route_after_reasoning,
    route_after_approval,
    route_after_processing,
)


logger = logging.getLogger(__name__)


class GraphAgentResult(AgentResult):

    thread_id: str

    approval_request: ApprovalRequest | None = None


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

        self.approval_policy = ApprovalPolicy(
            self.registry
        )

        self.approval_node = ApprovalNode(
            self.approval_policy
        )

        self.graph = self._build_graph()

    def _build_graph(self):

        builder = StateGraph(AgentGraphState)

        builder.add_node(
            "reason",
            self.nodes.reason,
        )

        builder.add_node(
            "approval",
            self._request_approval,
        )

        builder.add_node(
            "execute_tools",
            self._execute_authorized_tools,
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
                "approval": "approval",
                "validate_answer": "validate_answer",
                "end": END,
            },
        )

        builder.add_conditional_edges(
            "approval",
            route_after_approval,
            {
                "execute_tools": "execute_tools",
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
                3 * self.config.max_iterations + 5
            ),
        }

    def _request_approval(
        self,
        graph_state: AgentGraphState,
        config: RunnableConfig,
    ) -> dict:

        request = self.approval_node.evaluate(
            graph_state,
            config,
        )

        if (
            request is not None
            and self.checkpointer is None
        ):

            state = AgentState.model_validate(
                graph_state["agent"]
            )

            state.status = AgentStatus.FAILED

            state.error = (
                "Protected tools require checkpointing"
            )

            return {
                "agent": state.model_dump(mode="json"),
                "response": None,
                "approval_decision": None,
            }

        return self.approval_node.request_approval(
            graph_state,
            config,
        )

    async def _execute_authorized_tools(
        self,
        graph_state: AgentGraphState,
        config: RunnableConfig,
    ) -> dict:

        request = self.approval_node.evaluate(
            graph_state,
            config,
        )

        if request is None:

            result = await self.nodes.execute_tools(
                graph_state
            )

            return {
                **result,
                "approval_decision": None,
            }

        raw_decision = graph_state.get(
            "approval_decision"
        )

        if raw_decision is None:

            raise PermissionError(
                "Protected tool batch is not authorized"
            )

        decision = ApprovalDecision.model_validate(
            raw_decision
        )

        if (
            not decision.approved
            or decision.approval_id != request.approval_id
        ):

            raise PermissionError(
                "Invalid tool batch authorization"
            )

        response = AgentLLMResponse.model_validate(
            graph_state["response"]
        )

        with authorize_tool_calls(
            response.tool_calls
        ):

            result = await self.nodes.execute_tools(
                graph_state
            )

        return {
            **result,
            "approval_decision": None,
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

            approval_request = None

            if result.status == AgentStatus.AWAITING_APPROVAL:

                approval_request = (
                    await self.get_pending_approval(
                        thread_id
                    )
                )

            return GraphAgentResult(
                **result.model_dump(),
                thread_id=thread_id,
                approval_request=approval_request,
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
        graph_input: AgentGraphState | Command | None,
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

            if "agent" in snapshot:

                self._synchronize_state(
                    state=state,
                    graph_state=snapshot,
                )

        if state.status == AgentStatus.RUNNING:

            if self.checkpointer is not None:

                request = await self.get_pending_approval(
                    thread_id
                )

                if request is not None:

                    state.status = (
                        AgentStatus.AWAITING_APPROVAL
                    )

                    state.error = None

                    state.final_answer = None

                    return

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

    async def get_pending_approval(
        self,
        thread_id: str,
    ) -> ApprovalRequest | None:

        snapshot = await self.get_checkpoint(
            thread_id
        )

        interrupts = [
            pending
            for task in snapshot.tasks
            if task.name == "approval"
            for pending in task.interrupts
        ]

        if not interrupts:

            return None

        if len(interrupts) != 1:

            raise RuntimeError(
                "Expected exactly one approval interrupt"
            )

        return ApprovalRequest.model_validate(
            interrupts[0].value
        )

    async def resume(
        self,
        thread_id: str,
        decision: ApprovalDecision | None = None,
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

        pending = await self.get_pending_approval(
            thread_id
        )

        graph_input = None

        if pending is not None:

            if decision is None:

                raise ValueError(
                    "Human approval decision is required"
                )

            if decision.approval_id != pending.approval_id:

                raise ValueError(
                    "Approval ID does not match pending request"
                )

            graph_input = Command(
                resume=decision.model_dump(mode="json")
            )

        elif decision is not None:

            raise ValueError(
                "No pending approval request"
            )

        start_time = perf_counter()

        await self._stream_execution(
            state=state,
            graph_input=graph_input,
            thread_id=thread_id,
        )

        approval_request = None

        if state.status == AgentStatus.AWAITING_APPROVAL:

            approval_request = (
                await self.get_pending_approval(
                    thread_id
                )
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
            approval_request=approval_request,
        )