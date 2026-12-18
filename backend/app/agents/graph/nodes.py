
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

        remaining_calls = (
            self.agent.config.max_tool_calls
            - state.total_tool_calls
        )

        if len(response.tool_calls) > remaining_calls:
            state.status = AgentStatus.MAX_TOOL_CALLS
            state.error = (
                "Maximum tool call limit reached"
            )

            return {
                "agent": state.model_dump(mode="json"),
                "response": None,
            }

        state.messages.append(
            response.to_message()
        )

        meaningful_progress = False

        for tool_call in response.tool_calls:

            start = perf_counter()

            rejection = None

            if self.agent.execution_guard is not None:
                rejection = (
                    self.agent.execution_guard.validate(
                        tool_call=tool_call,
                        state=state,
                    )
                )

            if rejection is not None:
                result = ToolResult(
                    tool_call_id=tool_call.id,
                    tool_name=tool_call.name,
                    success=False,
                    error=rejection,
                )

            else:
                result = (
                    await self.agent.executor.execute(
                        tool_call
                    )
                )

            duration_ms = (
                perf_counter() - start
            ) * 1000

            state.total_tool_calls += 1

            state.traces.append(
                ToolExecutionTrace(
                    iteration=state.iterations,
                    tool_call=tool_call,
                    tool_result=result,
                    duration_ms=duration_ms,
                )
            )

            state.messages.append(
                result.to_message()
            )

            if result.success:

                signature = (
                    self.agent._tool_signature(
                        name=tool_call.name,
                        arguments=tool_call.arguments,
                    )
                )

                if signature not in signatures:
                    signatures.add(signature)
                    meaningful_progress = True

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

        if not response.content:
            state.status = AgentStatus.FAILED
            state.error = (
                "Agent received an empty response"
            )

            return {
                "agent": state.model_dump(mode="json"),
                "response": None,
            }

        state.messages.append(
            response.to_message()
        )

        retry_manager = self._restore_retry_manager(
            graph_state,
            state,
        )

        simulated_call = (
            AgentResponseValidator
            .contains_simulated_tool_call(
                content=response.content,
                registered_tools=(
                    self.agent.registry.list_tools()
                ),
            )
        )

        if simulated_call:

            state.reliability.simulated_tool_call_failures += 1

            self.agent._request_correction(
                state=state,
                retry_manager=retry_manager,
                correction_type=(
                    CorrectionType.SIMULATED_TOOL_CALL
                ),
                prompt=CORRECTIVE_TOOL_CALL_PROMPT,
                terminal_error=(
                    "Model repeatedly generated "
                    "textual tool calls instead "
                    "of native tool invocations"
                ),
            )

        else:

            validation = FinalAnswerValidator.validate(
                answer=response.content,
                traces=state.traces,
            )

            state.reliability.final_answer_attempts += 1

            if state.reliability.final_answer_attempts == 1:
                state.reliability.first_pass_citation_valid = (
                    validation.citation_valid
                )

            state.reliability.final_citation_valid = (
                validation.citation_valid
            )

            if not validation.valid:

                state.reliability.invalid_final_answer_failures += 1

                self.agent._request_correction(
                    state=state,
                    retry_manager=retry_manager,
                    correction_type=(
                        CorrectionType.INVALID_FINAL_ANSWER
                    ),
                    prompt=validation.corrective_prompt(),
                    terminal_error=(
                        "Final answer failed validation "
                        "and could not be corrected"
                    ),
                )

            else:

                retry_manager.record_progress()

                state.final_answer = response.content

                state.status = AgentStatus.COMPLETED

        return {
            "agent": state.model_dump(mode="json"),
            "response": None,
            "consecutive_retries": (
                retry_manager.consecutive_retries
            ),
        }
