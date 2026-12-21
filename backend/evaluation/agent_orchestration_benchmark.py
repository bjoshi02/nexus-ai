import argparse
import asyncio
import json
import math
import statistics

from pathlib import Path
from time import perf_counter
from unittest.mock import AsyncMock

from langgraph.checkpoint.memory import InMemorySaver

from backend.app.agents.agent import Agent
from backend.app.agents.graph.graph_agent import GraphAgent
from backend.app.agents.graph.checkpoint import (
    checkpoint_manager,
)
from backend.app.agents.models import (
    AgentLLMResponse,
    ToolCall,
)
from backend.app.agents.state import AgentConfig
from backend.app.agents.tool_registry import ToolRegistry
from backend.app.agents.tools.calculator import CalculatorTool


QUESTION = (
    "Multiply 12 by 8 using the calculator. "
    "Then add 4 to the observed result using "
    "another calculator call. Report the final result."
)


def scripted_responses():
    return [
        AgentLLMResponse(
            tool_calls=[
                ToolCall(
                    id="call_1",
                    name="calculator",
                    arguments=json.dumps({
                        "operation": "multiply",
                        "a": 12,
                        "b": 8,
                    }),
                )
            ],
        ),
        AgentLLMResponse(
            tool_calls=[
                ToolCall(
                    id="call_2",
                    name="calculator",
                    arguments=json.dumps({
                        "operation": "add",
                        "a": 96,
                        "b": 4,
                    }),
                )
            ],
        ),
        AgentLLMResponse(
            content="Result: 100."
        ),
    ]


def build_engine(mode, saver=None):
    service = AsyncMock()

    registry = ToolRegistry()
    registry.register(CalculatorTool())

    kwargs = {
        "llm_service": service,
        "registry": registry,
        "config": AgentConfig(
            max_iterations=8,
            max_tool_calls=8,
            max_correction_retries=2,
            max_consecutive_correction_retries=2,
            temperature=0.0,
            enable_parallel_tools=False,
        ),
    }

    if mode == "custom":
        agent = Agent(**kwargs)
    else:
        agent = GraphAgent(
            **kwargs,
            checkpointer=saver,
        )

    return agent, service


def validate_execution(result, service):
    assert result.success, (
        f"Execution failed: {result.error}"
    )

    assert result.answer == "Result: 100."
    assert result.total_tool_calls == 2
    assert result.iterations == 3
    assert result.correction_retries == 0

    assert (
        service.generate_with_tools.await_count == 3
    )

    traces = result.traces

    assert len(traces) == 2

    assert all(
        trace.tool_result.success
        for trace in traces
    )

    assert traces[0].iteration < traces[1].iteration

    assert (
        traces[0].tool_result.output["result"] == 96
    )

    assert (
        traces[1].tool_result.output["result"] == 100
    )


async def execute_trial(mode, agent, service):
    service.reset_mock()

    service.generate_with_tools.side_effect = (
        scripted_responses()
    )

    started = perf_counter()

    result = await agent.run(
        question=QUESTION
    )

    elapsed_ms = (
        perf_counter() - started
    ) * 1000

    validate_execution(result, service)

    thread_id = getattr(
        result,
        "thread_id",
        None,
    )

    # Verify checkpoint availability outside the
    # measured execution interval.
    if mode in {
        "langgraph-memory",
        "langgraph-postgres",
    }:
        assert thread_id is not None

        checkpoint = await agent.get_checkpoint(
            thread_id
        )

        assert checkpoint is not None

    return {
        "mode": mode,
        "wall_ms": elapsed_ms,
        "agent_ms": result.duration_ms,
        "llm_ms": result.llm_duration_ms,
        "tool_ms": result.tool_duration_ms,
        "iterations": result.iterations,
        "tool_calls": result.total_tool_calls,
        "thread_id": thread_id,
        "success": True,
    }


def percentile(values, fraction):
    ordered = sorted(values)

    index = (
        math.ceil(len(ordered) * fraction) - 1
    )

    return ordered[max(0, index)]


def summarize(rows):
    durations = [
        row["wall_ms"]
        for row in rows
    ]

    return {
        "runs": len(rows),
        "success_rate": (
            sum(row["success"] for row in rows)
            / len(rows)
        ),
        "mean_ms": statistics.mean(durations),
        "p50_ms": statistics.median(durations),
        "p95_ms": percentile(durations, 0.95),
        "min_ms": min(durations),
        "max_ms": max(durations),
    }


def print_summary(summary):
    print("\n" + "=" * 92)
    print("NEXUSAI ORCHESTRATION BENCHMARK")
    print("=" * 92)

    print(
        f"{'Engine':<25}"
        f"{'Runs':>8}"
        f"{'Mean(ms)':>14}"
        f"{'P50(ms)':>14}"
        f"{'P95(ms)':>14}"
        f"{'Relative':>14}"
    )

    print("-" * 92)

    baseline = summary["custom"]["mean_ms"]

    for mode, metrics in summary.items():
        relative = metrics["mean_ms"] / baseline

        print(
            f"{mode:<25}"
            f"{metrics['runs']:>8}"
            f"{metrics['mean_ms']:>14.3f}"
            f"{metrics['p50_ms']:>14.3f}"
            f"{metrics['p95_ms']:>14.3f}"
            f"{relative:>13.2f}x"
        )

    print("=" * 92)


async def main(args):
    engines = {
        "custom": build_engine("custom"),
        "langgraph": build_engine("langgraph"),
        "langgraph-memory": build_engine(
            "langgraph-memory",
            saver=InMemorySaver(),
        ),
    }

    try:
        if args.postgres:
            await checkpoint_manager.connect()

            engines["langgraph-postgres"] = (
                build_engine(
                    "langgraph-postgres",
                    saver=checkpoint_manager.saver,
                )
            )

        modes = list(engines)
        rows = []

        for _ in range(args.warmup):
            for mode in modes:
                print(f"Warming up {mode}...")

                agent, service = engines[mode]

                await execute_trial(
                    mode,
                    agent,
                    service,
                )

        for index in range(args.runs):
            # Rotate execution order to reduce
            # systematic ordering bias.
            offset = index % len(modes)

            execution_order = (
                modes[offset:] + modes[:offset]
            )

            for mode in execution_order:
                agent, service = engines[mode]

                row = await execute_trial(
                    mode,
                    agent,
                    service,
                )

                rows.append(row)

        summary = {
            mode: summarize([
                row
                for row in rows
                if row["mode"] == mode
            ])
            for mode in modes
        }

        print_summary(summary)

        report = {
            "benchmark": "agent_orchestration",
            "llm": "scripted",
            "runs": args.runs,
            "warmup": args.warmup,
            "summary": summary,
            "results": rows,
        }

        output = Path(args.output)

        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output.write_text(
            json.dumps(report, indent=2)
        )

        print("\nResults saved:", output)

    finally:
        if args.postgres:
            await checkpoint_manager.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--runs",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--postgres",
        action="store_true",
    )

    parser.add_argument(
        "--output",
        default=(
            "backend/evaluation/results/"
            "day30/orchestration.json"
        ),
    )

    args = parser.parse_args()

    if args.runs < 1 or args.warmup < 0:
        parser.error("Invalid trial counts")

    asyncio.run(main(args))