import asyncio
import json

from backend.app.agents.agent import Agent
from backend.app.agents.state import AgentConfig
from backend.app.agents.tool_registry import (
    ToolRegistry,
)
from backend.app.agents.tools.calculator import (
    CalculatorTool,
)
from backend.app.services.llm_service import (
    llm_service,
)


QUESTIONS = [
    (
        "Direct response",
        "Hello! What can you help me with?",
    ),
    (
        "Single-step calculation",
        "Calculate 37 multiplied by 19.",
    ),
    (
        "Multi-step calculation",
        "Multiply 18 by 7, then add 34 to "
        "the result, then calculate 15 percent "
        "of the resulting value. Use the calculator "
        "for each operation.",
    ),
    (
        "Independent calculations",
        "Calculate 125 multiplied by 8, and "
        "separately calculate 144 divided by 12.",
    ),
    (
        "Percentage comparison",
        "An employee's annual leaves increased "
        "from 24 to 30. Calculate the percentage "
        "increase.",
    ),
    (
        "Invalid mathematical operation",
        "Calculate 100 divided by zero.",
    ),
]


async def main():

    registry = ToolRegistry()

    registry.register(CalculatorTool())

    agent = Agent(
        llm_service=llm_service,
        registry=registry,
        config=AgentConfig(
            max_iterations=8,
            max_tool_calls=15,
            temperature=0.0,
        ),
    )

    print("=" * 90)
    print("NEXUSAI AUTONOMOUS AGENT DEMO")
    print("=" * 90)

    print(f"Provider: {llm_service.provider}")
    print(f"Model: {llm_service.model}")
    print(f"Tools: {registry.list_tools()}")

    results = []

    for index, (name, question) in enumerate(
        QUESTIONS,
        start=1,
    ):

        print("\n" + "-" * 90)

        print(
            f"[{index}/{len(QUESTIONS)}] {name}"
        )

        print(f"Question: {question}")

        result = await agent.run(question)

        results.append((name, result))

        print("\nExecution trace:")

        if not result.traces:

            print("No tools invoked")

        for trace in result.traces:

            print(
                f"\nIteration {trace.iteration} "
                f"| Tool: {trace.tool_call.name}"
            )

            print(
                f"Arguments: "
                f"{trace.tool_call.arguments}"
            )

            print(
                f"Success: "
                f"{trace.tool_result.success}"
            )

            if trace.tool_result.success:

                print(
                    "Output: "
                    + json.dumps(
                        trace.tool_result.output
                    )
                )

            else:

                print(
                    f"Error: "
                    f"{trace.tool_result.error}"
                )

            print(
                f"Duration: "
                f"{trace.duration_ms:.2f} ms"
            )

        print("\nFinal answer:")

        print(
            result.answer
            or result.error
            or "No answer"
        )

        print(f"\nStatus: {result.status.value}")

        print(
            f"Iterations: {result.iterations}"
        )

        print(
            f"Tool calls: {result.total_tool_calls}"
        )

        print(
            f"Total duration: "
            f"{result.duration_ms:.2f} ms"
        )

        print(
            f"LLM duration: "
            f"{result.llm_duration_ms:.2f} ms"
        )

        print(
            f"Tool duration: "
            f"{result.tool_duration_ms:.2f} ms"
        )

    print("\n" + "=" * 90)
    print("EXECUTION SUMMARY")
    print("=" * 90)

    print(
        f"{'Scenario':<35}"
        f"{'Status':<20}"
        f"{'Steps':>8}"
        f"{'Tools':>8}"
        f"{'Time(ms)':>12}"
    )

    print("-" * 90)

    for name, result in results:

        print(
            f"{name:<35}"
            f"{result.status.value:<20}"
            f"{result.iterations:>8}"
            f"{result.total_tool_calls:>8}"
            f"{result.duration_ms:>12.2f}"
        )

    completed = sum(
        result.success
        for _, result in results
    )

    print("-" * 90)

    print(
        f"Completed executions: "
        f"{completed}/{len(results)}"
    )

    print("=" * 90)


if __name__ == "__main__":

    asyncio.run(main())