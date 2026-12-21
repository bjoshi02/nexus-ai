import argparse
import asyncio
import json

from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter

from backend.app.agents.agent_factory import (
    create_agent,
)

from backend.app.agents.graph.checkpoint import (
    checkpoint_manager,
)

from backend.app.agents.state import AgentConfig

from backend.app.api.agent import (
    build_agent_response,
)

from backend.app.database.connection import database

from backend.app.services.embedding_service import (
    embedding_service,
)

from backend.app.services.llm_service import (
    llm_service,
    agent_llm_service,
)

from backend.evaluation.agent_evaluator import (
    evaluate_agent,
)


BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "agent_dataset.json"

DEFAULT_OUTPUT = (
    BASE_DIR
    / "results"
    / "day30"
    / "agent_benchmark.json"
)

MODES = (
    "custom",
    "langgraph",
    "langgraph-postgres",
)


def load_dataset(suite: str) -> list[dict]:

    with DATASET_PATH.open() as file:

        dataset = json.load(file)

    if suite == "all":

        return dataset

    return [
        case
        for case in dataset
        if case["category"] == suite
    ]


def make_agent(mode: str):

    config = AgentConfig(
        max_iterations=12,
        max_tool_calls=15,
        max_correction_retries=5,
        max_consecutive_correction_retries=2,
        temperature=0.0,
        enable_parallel_tools=False,
    )

    if mode == "langgraph-postgres":

        return create_agent(
            engine="langgraph",
            config=config,
            checkpointer=checkpoint_manager.saver,
        )

    return create_agent(
        engine=mode,
        config=config,
    )


def quantile(
    values: list[float],
    percentile: float,
) -> float:

    ordered = sorted(values)

    position = (
        len(ordered) - 1
    ) * percentile

    lower = int(position)

    upper = min(
        lower + 1,
        len(ordered) - 1,
    )

    fraction = position - lower

    return (
        ordered[lower]
        + fraction * (
            ordered[upper] - ordered[lower]
        )
    )


def average_optional(values):

    applicable = [
        value
        for value in values
        if value is not None
    ]

    return (
        mean(applicable)
        if applicable
        else None
    )


def check_rate(rows, name):

    return average_optional([
        row["checks"].get(name)
        for row in rows
    ])


def summarize(rows: list[dict]) -> dict:

    latencies = [
        row["wall_duration_ms"]
        for row in rows
    ]

    return {
        "cases": len(rows),
        "task_success_rate": mean(
            row["task_success"]
            for row in rows
        ),
        "first_pass_success_rate": mean(
            row["first_pass_success"]
            for row in rows
        ),
        "tool_selection_rate": check_rate(
            rows, "tool_selection"
        ),
        "answer_correctness_rate": check_rate(
            rows, "answer_correct"
        ),
        "argument_accuracy": average_optional([
            row["argument_accuracy"]
            for row in rows
        ]),
        "calculator_result_accuracy": (
            average_optional([
                row["calculator_result_accuracy"]
                for row in rows
            ])
        ),
        "citation_integrity_rate": check_rate(
            rows, "citation_integrity"
        ),
        "dependency_order_rate": check_rate(
            rows, "dependency_order"
        ),
        "evidence_coverage_rate": check_rate(
            rows, "evidence_coverage"
        ),
        "avg_iterations": mean(
            row["iterations"]
            for row in rows
        ),
        "avg_tool_calls": mean(
            row["attempted_calls"]
            for row in rows
        ),
        "avg_corrections": mean(
            row["corrections"]
            for row in rows
        ),
        "correction_rate": mean(
            row["corrections"] > 0
            for row in rows
        ),
        "unmatched_calculator_attempts": sum(
            row["unmatched_calculator_attempts"]
            for row in rows
        ),
        "avg_latency_ms": mean(latencies),
        "p50_latency_ms": quantile(
            latencies, 0.50
        ),
        "p95_latency_ms": quantile(
            latencies, 0.95
        ),
    }


def percentage(value):

    if value is None:

        return "N/A"

    return f"{100 * value:.1f}%"


def print_summary(summary: dict):

    print("\n" + "=" * 110)
    print("NEXUSAI AGENT BENCHMARK")
    print("=" * 110)

    print(
        f"{'Engine':<24}"
        f"{'Success':>10}"
        f"{'First pass':>12}"
        f"{'Tools':>10}"
        f"{'Args':>10}"
        f"{'Avg(s)':>10}"
        f"{'P95(s)':>10}"
        f"{'Retries':>10}"
    )

    print("-" * 110)

    for mode, item in summary.items():

        print(
            f"{mode:<24}"
            f"{percentage(item['task_success_rate']):>10}"
            f"{percentage(item['first_pass_success_rate']):>12}"
            f"{percentage(item['tool_selection_rate']):>10}"
            f"{percentage(item['argument_accuracy']):>10}"
            f"{item['avg_latency_ms'] / 1000:>10.2f}"
            f"{item['p95_latency_ms'] / 1000:>10.2f}"
            f"{item['avg_corrections']:>10.2f}"
        )

    print("=" * 110)


async def run_case(
    agent,
    mode: str,
    case: dict,
    repeat: int,
) -> dict:

    start = perf_counter()

    result = await agent.run(
        question=case["question"],
        history=case.get("history"),
    )

    wall_duration = (
        perf_counter() - start
    ) * 1000

    response = build_agent_response(
        result=result,
        model=agent.llm_service.model,
        provider=agent.llm_service.provider,
    )

    evaluation = evaluate_agent(
        case=case,
        result=result,
        response=response,
    )

    failures = [
        name
        for name, passed in
        evaluation["checks"].items()
        if passed is False
    ]

    status = (
        "PASS"
        if evaluation["task_success"]
        else "FAIL"
    )

    print(
        f"[{mode}] {case['id']:<24}"
        f" | {status}"
        f" | {wall_duration / 1000:.2f}s"
        f" | iterations={result.iterations}"
        f" | calls={result.total_tool_calls}"
        f" | corrections={result.correction_retries}",
        flush=True,
    )

    if failures:

        print("  Failed checks:", ", ".join(failures))

    return {
        "mode": mode,
        "repeat": repeat,
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "status": result.status.value,
        "answer": result.answer,
        "error": result.error,
        "wall_duration_ms": wall_duration,
        "tools": [
            {
                "iteration": trace.iteration,
                "name": trace.tool_call.name,
                "arguments": (
                    trace.tool_call.arguments
                ),
                "success": trace.tool_result.success,
                "output": (
                    trace.tool_result.output
                    if trace.tool_call.name == "calculator"
                    else None
                ),
            }
            for trace in result.traces
        ],
        **evaluation,
    }


async def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--modes",
        nargs="+",
        choices=MODES,
        default=["custom", "langgraph"],
    )

    parser.add_argument(
        "--suite",
        choices=["all", "core", "rag"],
        default="all",
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    args = parser.parse_args()

    if args.runs <= 0:

        parser.error("--runs must be positive")

    modes = list(dict.fromkeys(args.modes))

    cases = load_dataset(args.suite)

    rows = []

    postgres_enabled = (
        "langgraph-postgres" in modes
    )

    try:

        await database.connect()

        if postgres_enabled:

            await checkpoint_manager.connect()

        agents = {
            mode: make_agent(mode)
            for mode in modes
        }

        print("Agent model:", agent_llm_service.model)
        print("RAG model:", llm_service.model)
        print("Scenarios:", len(cases))
        print("Repeats:", args.runs)
        print("Modes:", modes)

        for mode, agent in agents.items():

            print(f"Warming up {mode}...")

            warmup = await agent.run("Hello!")

            if not warmup.success:

                raise RuntimeError(
                    f"{mode} warmup failed: "
                    f"{warmup.error}"
                )

        for repeat in range(args.runs):

            print(
                f"\nRun {repeat + 1}/{args.runs}"
            )

            for index, case in enumerate(cases):

                # Alternate engine ordering to reduce
                # systematic execution-order bias.
                offset = (
                    repeat + index
                ) % len(modes)

                ordered_modes = (
                    modes[offset:]
                    + modes[:offset]
                )

                for mode in ordered_modes:

                    row = await run_case(
                        agent=agents[mode],
                        mode=mode,
                        case=case,
                        repeat=repeat + 1,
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

        by_category = {}

        for mode in modes:

            by_category[mode] = {}

            for category in ("core", "rag"):

                selected = [
                    row
                    for row in rows
                    if row["mode"] == mode
                    and row["category"] == category
                ]

                if selected:

                    by_category[mode][category] = (
                        summarize(selected)
                    )

        print_summary(summary)

        report = {
            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "agent_model": agent_llm_service.model,
            "rag_model": llm_service.model,
            "provider": agent_llm_service.provider,
            "suite": args.suite,
            "repeats": args.runs,
            "modes": modes,
            "agent_configuration": (
                next(iter(agents.values()))
                .config.model_dump(mode="json")
            ),
            "summary": summary,
            "by_category": by_category,
            "results": rows,
        }

        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with args.output.open("w") as file:

            json.dump(
                report,
                file,
                indent=2,
                ensure_ascii=False,
            )

        print("\nResults saved:", args.output)

    finally:

        if postgres_enabled:

            await checkpoint_manager.close()

        await database.close()

        await embedding_service.close()

        await llm_service.client.close()

        await agent_llm_service.client.close()


if __name__ == "__main__":

    asyncio.run(main())