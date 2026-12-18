
import asyncio
import json
import statistics

from time import perf_counter
from typing import ClassVar
from unittest.mock import AsyncMock

from pydantic import BaseModel, Field

from backend.app.agents.agent import Agent
from backend.app.agents.graph.graph_agent import GraphAgent
from backend.app.agents.models import AgentLLMResponse, ToolCall
from backend.app.agents.state import AgentConfig
from backend.app.agents.tool_registry import ToolRegistry
from backend.app.agents.tools.base import BaseTool


REPETITIONS = 5
TOOL_COUNT = 6
TOOL_DELAY = 0.2
CONCURRENCY_LIMIT = 3


class DelayArguments(BaseModel):

    delay: float = Field(gt=0, le=5)


class DelayTool(BaseTool):

    name = "delay_tool"

    description = "Simulate an asynchronous I/O operation."

    args_schema = DelayArguments

    parallel_safe: ClassVar[bool] = True

    async def execute(self, delay: float):

        await asyncio.sleep(delay)

        return {
            "completed": True,
            "delay": delay,
        }


def create_benchmark_agent(
    agent_class,
    parallel: bool,
):

    registry = ToolRegistry()
    registry.register(DelayTool())

    calls = [
        ToolCall(
            id=f"call_{i}",
            name="delay_tool",
            arguments=json.dumps({
                "delay": TOOL_DELAY,
            }),
        )
        for i in range(TOOL_COUNT)
    ]

    llm = AsyncMock()

    llm.generate_with_tools.side_effect = [
        AgentLLMResponse(
            tool_calls=calls,
            finish_reason="tool_calls",
        ),
        AgentLLMResponse(
            content="All operations completed.",
            finish_reason="stop",
        ),
    ]

    return agent_class(
        llm_service=llm,
        registry=registry,
        config=AgentConfig(
            max_iterations=5,
            max_tool_calls=15,
            enable_parallel_tools=parallel,
            max_parallel_tools=CONCURRENCY_LIMIT,
        ),
    )


async def benchmark(
    agent_class,
    parallel: bool,
):

    durations = []
    wall_durations = []
    cumulative_durations = []

    # Warm-up execution.
    warmup = create_benchmark_agent(
        agent_class,
        parallel,
    )

    warmup_result = await warmup.run(
        "Execute independent operations."
    )

    assert warmup_result.success

    for _ in range(REPETITIONS):

        agent = create_benchmark_agent(
            agent_class,
            parallel,
        )

        start = perf_counter()

        result = await agent.run(
            "Execute independent operations."
        )

        elapsed = (
            perf_counter() - start
        ) * 1000

        assert result.success
        assert result.total_tool_calls == TOOL_COUNT

        assert all(
            trace.tool_result.success
            for trace in result.traces
        )

        durations.append(elapsed)

        wall_durations.append(
            result.tool_wall_duration_ms
        )

        cumulative_durations.append(
            result.tool_duration_ms
        )

    return {
        "avg": statistics.mean(durations),
        "median": statistics.median(durations),
        "wall": statistics.mean(wall_durations),
        "cumulative": statistics.mean(
            cumulative_durations
        ),
    }


async def main():

    configurations = [
        ("Custom Sequential", Agent, False),
        ("Custom Parallel", Agent, True),
        ("LangGraph Sequential", GraphAgent, False),
        ("LangGraph Parallel", GraphAgent, True),
    ]

    results = {}

    print("=" * 100)
    print("NEXUSAI TOOL CONCURRENCY BENCHMARK")
    print("=" * 100)

    print(
        f"Tools: {TOOL_COUNT} | "
        f"Delay: {TOOL_DELAY}s | "
        f"Concurrency: {CONCURRENCY_LIMIT} | "
        f"Repetitions: {REPETITIONS}"
    )

    for name, agent_class, parallel in configurations:

        print(f"Evaluating {name}...")

        results[name] = await benchmark(
            agent_class,
            parallel,
        )

    print("-" * 100)

    print(
        f"{'Configuration':<25}"
        f"{'Avg(ms)':>15}"
        f"{'Median(ms)':>15}"
        f"{'Wall(ms)':>15}"
        f"{'Cumulative(ms)':>20}"
    )

    print("-" * 100)

    for name, result in results.items():

        print(
            f"{name:<25}"
            f"{result['avg']:>15.2f}"
            f"{result['median']:>15.2f}"
            f"{result['wall']:>15.2f}"
            f"{result['cumulative']:>20.2f}"
        )

    print("-" * 100)

    for engine in ["Custom", "LangGraph"]:

        sequential = results[
            f"{engine} Sequential"
        ]["avg"]

        parallel = results[
            f"{engine} Parallel"
        ]["avg"]

        speedup = sequential / parallel

        reduction = (
            1 - parallel / sequential
        ) * 100

        print(
            f"{engine}: "
            f"{speedup:.2f}x speedup | "
            f"{reduction:.2f}% latency reduction"
        )

    print("=" * 100)


if __name__ == "__main__":

    asyncio.run(main())
