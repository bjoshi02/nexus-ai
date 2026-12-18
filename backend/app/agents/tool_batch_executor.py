
import asyncio
import json
import logging

from time import perf_counter

from backend.app.agents.execution_guard import (
    ExecutionGuard,
)

from backend.app.agents.models import (
    AgentLLMResponse,
    ToolCall,
    ToolResult,
)

from backend.app.agents.state import (
    AgentConfig,
    AgentState,
    AgentStatus,
    ToolExecutionTrace,
)

from backend.app.agents.tool_executor import (
    ToolExecutor,
)

from backend.app.agents.tool_registry import (
    ToolRegistry,
)


logger = logging.getLogger(__name__)


class ToolBatchExecutor:

    def __init__(
        self,
        registry: ToolRegistry,
        executor: ToolExecutor,
        config: AgentConfig,
        execution_guard: ExecutionGuard | None = None,
    ):
        self.registry = registry
        self.executor = executor
        self.config = config
        self.execution_guard = execution_guard

    @staticmethod
    def tool_signature(
        name: str,
        arguments: str,
    ) -> tuple[str, str]:

        try:
            parsed = json.loads(arguments)

            normalized = json.dumps(
                parsed,
                sort_keys=True,
                separators=(",", ":"),
            )

        except (ValueError, TypeError):
            normalized = arguments

        return name, normalized

    def _can_execute_in_parallel(
        self,
        calls: list[ToolCall],
    ) -> bool:

        if not self.config.enable_parallel_tools:
            return False

        if self.config.max_parallel_tools <= 1:
            return False

        if len(calls) <= 1:
            return False

        # Guards may depend on mutable execution state.
        # Keep guarded execution sequential initially.
        if self.execution_guard is not None:
            return False

        for call in calls:

            if call.name not in self.registry:
                return False

            tool = self.registry.get(call.name)

            if not tool.parallel_safe:
                return False

        return True

    async def _execute_one(
        self,
        tool_call: ToolCall,
        state: AgentState,
    ) -> ToolExecutionTrace:

        start = perf_counter()

        try:
            rejection = None

            if self.execution_guard is not None:

                rejection = self.execution_guard.validate(
                    tool_call=tool_call,
                    state=state,
                )

            if rejection is not None:

                logger.warning(
                    "Tool call rejected | Tool: %s",
                    tool_call.name,
                )

                result = ToolResult(
                    tool_call_id=tool_call.id,
                    tool_name=tool_call.name,
                    success=False,
                    error=rejection,
                )

            else:

                result = await self.executor.execute(
                    tool_call
                )

        except Exception:

            logger.exception(
                "Unexpected tool batch failure | Tool: %s",
                tool_call.name,
            )

            result = ToolResult(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                success=False,
                error="Internal tool execution error",
            )

        return ToolExecutionTrace(
            iteration=state.iterations,
            tool_call=tool_call,
            tool_result=result,
            duration_ms=(
                perf_counter() - start
            ) * 1000,
        )

    async def _execute_parallel(
        self,
        calls: list[ToolCall],
        state: AgentState,
    ) -> list[ToolExecutionTrace]:

        semaphore = asyncio.Semaphore(
            self.config.max_parallel_tools
        )

        async def execute_bounded(
            call: ToolCall,
        ) -> ToolExecutionTrace:

            async with semaphore:

                return await self._execute_one(
                    tool_call=call,
                    state=state,
                )

        return await asyncio.gather(
            *[
                execute_bounded(call)
                for call in calls
            ]
        )

    def _record_trace(
        self,
        state: AgentState,
        trace: ToolExecutionTrace,
        successful_signatures: set[tuple[str, str]],
    ) -> bool:

        state.total_tool_calls += 1

        state.traces.append(trace)

        state.messages.append(
            trace.tool_result.to_message()
        )

        if not trace.tool_result.success:
            return False

        signature = self.tool_signature(
            name=trace.tool_call.name,
            arguments=trace.tool_call.arguments,
        )

        if signature in successful_signatures:
            return False

        successful_signatures.add(signature)

        return True

    async def execute(
        self,
        state: AgentState,
        response: AgentLLMResponse,
        successful_signatures: set[tuple[str, str]],
    ) -> bool:

        calls = response.tool_calls

        remaining_calls = (
            self.config.max_tool_calls
            - state.total_tool_calls
        )

        if len(calls) > remaining_calls:

            state.status = AgentStatus.MAX_TOOL_CALLS

            state.error = (
                "Maximum tool call limit reached"
            )

            return False

        state.messages.append(
            response.to_message()
        )

        meaningful_progress = False

        start = perf_counter()

        try:

            if self._can_execute_in_parallel(calls):

                logger.debug(
                    "Executing %d tools concurrently",
                    len(calls),
                )

                traces = await self._execute_parallel(
                    calls=calls,
                    state=state,
                )

                # gather preserves the original input order.
                for trace in traces:

                    progress = self._record_trace(
                        state=state,
                        trace=trace,
                        successful_signatures=(
                            successful_signatures
                        ),
                    )

                    meaningful_progress |= progress

            else:

                for call in calls:

                    trace = await self._execute_one(
                        tool_call=call,
                        state=state,
                    )

                    progress = self._record_trace(
                        state=state,
                        trace=trace,
                        successful_signatures=(
                            successful_signatures
                        ),
                    )

                    meaningful_progress |= progress

        finally:

            state.tool_wall_duration_ms += (
                perf_counter() - start
            ) * 1000

        return meaningful_progress
