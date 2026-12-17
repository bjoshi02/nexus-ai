import asyncio
import json
import math

from backend.app.agents.agent import Agent
from backend.app.agents.state import (
    AgentConfig,
    AgentResult,
)
from backend.app.agents.tool_registry import (
    ToolRegistry,
)
from backend.app.agents.tools.calculator import (
    CalculatorTool,
)
from backend.app.agents.tools.random_number import (
    RandomNumberTool,
)
from backend.app.services.llm_service import (
    llm_service,
)


QUESTION = (
    "Generate a random integer between 1000 and 9999 "
    "using the random_number tool. "
    "Wait for the actual generated number. "
    "Then multiply that number by 7 using the calculator. "
    "Wait for the multiplication result. "
    "Then calculate 15 percent of that result using "
    "the calculator percentage_of operation. "
    "Report the generated number, multiplication result "
    "and final percentage result."
)


def validate_execution(
    result: AgentResult,
) -> dict[str, bool]:

    checks = {
        "execution_completed": result.success,
        "three_tool_calls": (
            result.total_tool_calls == 3
            and len(result.traces) == 3
        ),
        "all_tools_succeeded": False,
        "correct_tool_order": False,
        "separate_iterations": False,
        "valid_random_number": False,
        "multiplication_dependency": False,
        "multiplication_correct": False,
        "percentage_dependency": False,
        "percentage_correct": False,
        "final_answer_after_tools": False,
    }

    if not checks["three_tool_calls"]:
        return checks

    first, second, third = result.traces

    checks["all_tools_succeeded"] = all(
        trace.tool_result.success
        for trace in result.traces
    )

    checks["correct_tool_order"] = (
        first.tool_call.name == "random_number"
        and second.tool_call.name == "calculator"
        and third.tool_call.name == "calculator"
    )

    checks["separate_iterations"] = (
        first.iteration
        < second.iteration
        < third.iteration
    )

    checks["final_answer_after_tools"] = (
        result.success
        and bool(result.answer)
        and result.iterations > third.iteration
    )

    if not (
        checks["all_tools_succeeded"]
        and checks["correct_tool_order"]
    ):
        return checks

    random_args = json.loads(
        first.tool_call.arguments
    )

    multiply_args = json.loads(
        second.tool_call.arguments
    )

    percentage_args = json.loads(
        third.tool_call.arguments
    )

    random_value = first.tool_result.output["result"]

    multiplied_value = (
        second.tool_result.output["result"]
    )

    final_value = (
        third.tool_result.output["result"]
    )

    checks["valid_random_number"] = (
        random_args["minimum"] == 1000
        and random_args["maximum"] == 9999
        and isinstance(random_value, int)
        and 1000 <= random_value <= 9999
    )

    checks["multiplication_dependency"] = (
        multiply_args["operation"] == "multiply"
        and math.isclose(
            multiply_args["a"],
            random_value,
        )
        and math.isclose(
            multiply_args["b"],
            7,
        )
    )

    checks["multiplication_correct"] = math.isclose(
        multiplied_value,
        random_value * 7,
    )

    checks["percentage_dependency"] = (
        percentage_args["operation"] == "percentage_of"
        and math.isclose(
            percentage_args["a"],
            multiplied_value,
        )
        and math.isclose(
            percentage_args["b"],
            15,
        )
    )

    checks["percentage_correct"] = math.isclose(
        final_value,
        random_value * 7 * 0.15,
    )

    return checks


async def main():

    registry = ToolRegistry()

    registry.register(RandomNumberTool())
    registry.register(CalculatorTool())

    agent = Agent(
        llm_service=llm_service,
        registry=registry,
        config=AgentConfig(
            max_iterations=10,
            max_tool_calls=15,
            max_correction_retries=5,
            temperature=0.0,
        ),
    )

    total_runs = 5

    successful_runs = 0

    total_duration = 0.0

    total_iterations = 0

    total_corrections = 0

    print("=" * 90)
    print("NEXUSAI DEPENDENT TOOL EXECUTION BENCHMARK")
    print("=" * 90)

    print(f"Provider: {llm_service.provider}")
    print(f"Model: {llm_service.model}")
    print(f"Tools: {registry.list_tools()}")
    print(f"Runs: {total_runs}")

    for run in range(1, total_runs + 1):

        print("\n" + "-" * 90)
        print(f"RUN {run}/{total_runs}")
        print("-" * 90)

        result = await agent.run(QUESTION)

        total_duration += result.duration_ms
        total_iterations += result.iterations
        total_corrections += result.correction_retries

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

        print("\nFinal answer:")

        print(
            result.answer
            or result.error
            or "No answer"
        )

        checks = validate_execution(result)

        print("\nDependency validation:")

        for name, passed in checks.items():

            status = "PASS" if passed else "FAIL"

            print(f"{name:<35} {status}")

        passed = all(checks.values())

        if passed:
            successful_runs += 1

        print(f"\nStatus: {result.status.value}")
        print(f"Iterations: {result.iterations}")
        print(f"Tool calls: {result.total_tool_calls}")
        print(f"Corrections: {result.correction_retries}")

        print(
            f"Duration: "
            f"{result.duration_ms:.2f} ms"
        )

        print(
            "Execution validation: "
            + ("PASS" if passed else "FAIL")
        )

    print("\n" + "=" * 90)
    print("BENCHMARK SUMMARY")
    print("=" * 90)

    print(f"Total runs: {total_runs}")

    print(
        f"Successful dependent executions: "
        f"{successful_runs}/{total_runs}"
    )

    print(
        f"Dependency success rate: "
        f"{successful_runs / total_runs * 100:.2f}%"
    )

    print(
        f"Average iterations: "
        f"{total_iterations / total_runs:.2f}"
    )

    print(
        f"Total corrective retries: "
        f"{total_corrections}"
    )

    print(
        f"Average duration: "
        f"{total_duration / total_runs:.2f} ms"
    )

    print("=" * 90)


if __name__ == "__main__":

    asyncio.run(main())