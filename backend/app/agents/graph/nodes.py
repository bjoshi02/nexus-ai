
from time import perf_counter

from backend.app.agents.agent import (
    Agent,
    CORRECTIVE_TOOL_CALL_PROMPT,
)
from backend.app.agents.final_answer_validator import (
    FinalAnswerValidator,
)
from backend.app.agents.models import (
    AgentLLMResponse,
    ToolResult,
)
from backend.app.agents.response_validator import (
    AgentResponseValidator,
)
from backend.app.agents.retry_manager import (
    CorrectionType,
    RetryManager,
)
from backend.app.agents.state import (
    AgentState,
    AgentStatus,
    ToolExecutionTrace,
)
from backend.app.agents.graph.state import (
    AgentGraphState,
)


class AgentGraphNodes:

    def __init__(self, agent: Agent):
        self.agent = agent

    def _restore_retry_manager(
        self,
        graph_state: AgentGraphState,
        state: AgentState,
    ) -> RetryManager:

        manager = RetryManager(
            max_cumulative_retries=(
                self.agent.config.max_correction_retries
            ),
            max_consecutive_retries=(
                self.agent.config
                .max_consecutive_correction_retries
            ),
        )

        manager.total_retries = (
            state.correction_retries
        )

        manager.consecutive_retries = (
            graph_state["consecutive_retries"]
        )

        manager.peak_consecutive_retries = (
            state.reliability.peak_consecutive_retries
        )

        manager.retries_by_type = {
            CorrectionType.SIMULATED_TOOL_CALL: (
                state.reliability
                .tool_call_correction_retries
            ),
            CorrectionType.INVALID_FINAL_ANSWER: (
                state.reliability
                .final_answer_correction_retries
            ),
        }

        return manager

    async def reason(
        self,
        graph_state: AgentGraphState,
    ) -> dict:

        state = AgentState.model_validate(
            graph_state["agent"]
        )

        if (
            state.iterations
            >= self.agent.config.max_iterations
        ):
            state.status = AgentStatus.MAX_ITERATIONS
            state.error = (
                "Maximum agent iterations reached"
            )

            return {
                "agent": state.model_dump(mode="json"),
                "response": None,
            }

        state.iterations += 1

        start = perf_counter()

        try:
            response = (
                await self.agent.llm_service
                .generate_with_tools(
                    messages=state.messages,
                    tools=(
                        self.agent.registry.get_schemas()
                    ),
                    temperature=(
                        self.agent.config.temperature
                    ),
                )
            )

        except Exception:
            state.status = AgentStatus.FAILED
            state.error = (
                "Agent execution failed unexpectedly"
            )
            state.final_answer = None
            response = None

        finally:
            state.llm_duration_ms += (
                perf_counter() - start
            ) * 1000

        return {
            "agent": state.model_dump(mode="json"),
            "response": (
                response.model_dump(mode="json")
                if response is not None
                else None
            ),
        }

    async def execute_tools(
        self,
        graph_state: AgentGraphState,
    ) -> dict:

        state = AgentState.model_validate(
            graph_state["agent"]
        )

        response = AgentLLMResponse.model_validate(
            graph_state["response"]
        )

        signatures = {
            tuple(signature)
            for signature in
            graph_state["successful_signatures"]
        }

        meaningful_progress = (
            await self.agent._create_batch_executor().execute(
                state=state,
                response=response,
                successful_signatures=signatures,
            )
        )

        consecutive_retries = (
            graph_state["consecutive_retries"]
        )

        if meaningful_progress:
            consecutive_retries = 0

        return {
            "agent": state.model_dump(mode="json"),
            "response": None,
            "successful_signatures": sorted(signatures),
            "consecutive_retries": consecutive_retries,
        }

    def validate_answer(
        self,
        graph_state: AgentGraphState,
    ) -> dict:

        state = AgentState.model_validate(
            graph_state["agent"]
        )

        response = AgentLLMResponse.model_validate(
            graph_state["response"]
        )

        retry_manager = self._restore_retry_manager(
            graph_state,
            state,
        )

        self.agent._process_answer(
            state=state,
            response=response,
            retry_manager=retry_manager,
            registered_tools=(
                self.agent.registry.list_tools()
            ),
        )

        return {
            "agent": state.model_dump(mode="json"),
            "response": None,
            "consecutive_retries": (
                retry_manager.consecutive_retries
            ),
        }
