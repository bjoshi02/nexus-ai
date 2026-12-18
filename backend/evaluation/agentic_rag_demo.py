import asyncio
import json
import math
import re

from collections import Counter
from statistics import mean

from backend.app.agents.agent_factory import create_agent
from backend.app.agents.state import AgentResult
from backend.app.api.agent import build_agent_response
from backend.app.database.connection import database
from backend.app.models.agent import AgentQueryResponse
from backend.app.services.embedding_service import embedding_service
from backend.app.core.config import settings

from backend.app.services.llm_service import (
    llm_service,
    agent_llm_service,
)


RAG_TOOL = "search_knowledge_base"
CALCULATOR_TOOL = "calculator"


SCENARIOS = [
    {
        "id": "conversation",
        "name": "General conversation",
        "question": "Hello! What can you help me with?",
        "expected_tools": set(),
    },
    {
        "id": "calculation",
        "name": "Standalone calculation",
        "question": "Calculate 37 multiplied by 19.",
        "expected_tools": {CALCULATOR_TOOL},
    },
    {
        "id": "retrieval",
        "name": "Document retrieval",
        "question": (
            "What is the domestic hotel reimbursement limit?"
        ),
        "expected_tools": {RAG_TOOL},
    },
    {
        "id": "comparison",
        "name": "Policy comparison",
        "question": (
            "Compare the annual leave entitlements for "
            "2026 and 2027. Report the value for each "
            "year with document citations."
        ),
        "expected_tools": {RAG_TOOL},
    },
    {
        "id": "dependency",
        "name": "RAG and calculator dependency",
        "question": (
            "Retrieve the annual leave entitlements "
            "for 2026 and 2027 from the knowledge base. "
            "Wait for the actual retrieved values. "
            "Then use the calculator percentage_change "
            "operation to calculate the percentage increase. "
            "Cite the documents supporting both values."
        ),
        "expected_tools": {
            RAG_TOOL,
            CALCULATOR_TOOL,
        },
    },
    {
        "id": "abstention",
        "name": "Insufficient knowledge",
        "question": (
            "According to the uploaded company policies, "
            "what is the employee home solar panel "
            "installation reimbursement limit?"
        ),
        "expected_tools": {RAG_TOOL},
    },
]


ABSTENTION_PATTERN = re.compile(
    r"insufficient|not enough information|"
    r"cannot determine|unable to determine|"
    r"no information|not provided|not available|"
    r"does not contain|not mentioned|"
    r"could not find|not specified|unknown|"
    r"no relevant information|"
    r"unable to find|couldn't find|"
    r"cannot find|can't find|"
    r"did not find|could not locate|"
    r"unable to locate|do not have an answer",
    re.IGNORECASE,
)


ENTITLEMENT_PATTERN = re.compile(
    r"annual leave entitlement\s+is\s+"
    r"(\d+(?:\.\d+)?)\s+(?:paid\s+)?days",
    re.IGNORECASE,
)


EFFECTIVE_YEAR_PATTERN = re.compile(
    r"(?:effective\s+in|effective\s+year\s+is)"
    r"\s+((?:19|20)\d{2})",
    re.IGNORECASE,
)


CITATION_PATTERN = re.compile(
    r"\[([a-zA-Z0-9]+:\d+)\]"
)


def contains_number(
    text: str,
    expected: float,
) -> bool:

    normalized = re.sub(
        r"(?<=\d),(?=\d{3}\b)",
        "",
        text,
    )

    normalized = CITATION_PATTERN.sub(
        "",
        normalized,
    )

    numbers = re.findall(
        r"(?<![\w.])-?\d+(?:\.\d+)?",
        normalized,
    )

    return any(
        math.isclose(
            float(number),
            expected,
            rel_tol=0,
            abs_tol=1e-9,
        )
        for number in numbers
    )


def successful_traces(
    result: AgentResult,
    tool_name: str,
):

    return [
        trace
        for trace in result.traces
        if (
            trace.tool_call.name == tool_name
            and trace.tool_result.success
        )
    ]


def collect_leave_evidence(
    result: AgentResult,
    before_iteration: int | None = None,
) -> dict[str, set[float]]:

    evidence = {}

    for trace in successful_traces(
        result,
        RAG_TOOL,
    ):

        if (
            before_iteration is not None
            and trace.iteration >= before_iteration
        ):
            continue

        output = trace.tool_result.output

        if not isinstance(output, dict):
            continue

        if output.get("status") != "answered":
            continue

        for source in output.get("sources", []):

            content = source.get("content", "")

            years = set(
                EFFECTIVE_YEAR_PATTERN.findall(content)
            )

            values = ENTITLEMENT_PATTERN.findall(
                content
            )

            if len(years) != 1:
                continue

            year = next(iter(years))

            evidence.setdefault(
                year,
                set(),
            ).update(
                float(value)
                for value in values
            )

    return evidence


def has_expected_leave_evidence(
    evidence: dict[str, set[float]],
) -> bool:

    return (
        evidence.get("2026") == {24.0}
        and evidence.get("2027") == {30.0}
    )


def validate_calculator_result(
    result: AgentResult,
    operation: str,
    a: float,
    b: float,
    expected_result: float,
    require_evidence: bool = False,
) -> bool:

    for trace in successful_traces(
        result,
        CALCULATOR_TOOL,
    ):

        try:

            arguments = json.loads(
                trace.tool_call.arguments
            )

            output = trace.tool_result.output

            valid = (
                arguments["operation"] == operation
                and math.isclose(
                    float(arguments["a"]),
                    a,
                )
                and math.isclose(
                    float(arguments["b"]),
                    b,
                )
                and math.isclose(
                    float(output["result"]),
                    expected_result,
                )
            )

        except (
            KeyError,
            TypeError,
            ValueError,
            OverflowError,
        ):
            continue

        if not valid:
            continue

        if require_evidence:

            evidence = collect_leave_evidence(
                result,
                before_iteration=trace.iteration,
            )

            if not has_expected_leave_evidence(
                evidence
            ):
                continue

        return True

    return False


def validate_leave_citation_coverage(
    response: AgentQueryResponse,
) -> bool:

    cited_ids = set(
        CITATION_PATTERN.findall(
            response.answer or ""
        )
    )

    supported_years = set()

    expected = {
        "2026": 24.0,
        "2027": 30.0,
    }

    for source in response.sources:

        if source.citation_id not in cited_ids:
            continue

        years = set(
            EFFECTIVE_YEAR_PATTERN.findall(
                source.content
            )
        )

        values = {
            float(value)
            for value in ENTITLEMENT_PATTERN.findall(
                source.content
            )
        }

        if len(years) != 1:
            continue

        year = next(iter(years))

        if (
            year in expected
            and values == {expected[year]}
        ):
            supported_years.add(year)

    return supported_years == {"2026", "2027"}


def evaluate_scenario(
    scenario: dict,
    result: AgentResult,
    response: AgentQueryResponse,
) -> dict:

    scenario_id = scenario["id"]

    answer = response.answer or ""

    attempted_tools = {
        trace.tool_call.name
        for trace in result.traces
    }

    executed_tools = {
        trace.tool_call.name
        for trace in result.traces
        if trace.tool_result.success
    }

    successful_calls = sum(
        trace.tool_result.success
        for trace in result.traces
    )

    failed_calls = (
        len(result.traces) - successful_calls
    )

    checks = {
        "execution_completed": result.success,
        "tool_selection": (
            executed_tools == scenario["expected_tools"]
            and attempted_tools.issubset(
                scenario["expected_tools"]
            )
        ),
        "answer_correct": None,
        "evidence_coverage": None,
        "dependency_correct": None,
        "citation_integrity": response.citation_valid,
        "citation_coverage": None,
        "safe_abstention": None,
    }

    if scenario_id == "conversation":

        checks["answer_correct"] = (
            bool(answer.strip())
            and not answer.lstrip().startswith(("{", "["))
            and not result.traces
        )

    elif scenario_id == "calculation":

        checks["answer_correct"] = (
            contains_number(answer, 703)
            and validate_calculator_result(
                result=result,
                operation="multiply",
                a=37,
                b=19,
                expected_result=703,
            )
        )

    elif scenario_id == "retrieval":

        cited_ids = set(
            CITATION_PATTERN.findall(answer)
        )

        checks["answer_correct"] = (
            contains_number(answer, 6500)
            and bool(re.search(
                r"per\s+night",
                answer,
                re.IGNORECASE,
            ))
        )

        checks["evidence_coverage"] = any(
            re.search(
                r"domestic hotel reimbursement"
                r"\s+is\s+capped\s+at\s+"
                r"INR\s+6,?500\s+per\s+night",
                source.content,
                re.IGNORECASE,
            )
            for source in response.sources
        )

        checks["citation_coverage"] = any(
            source.citation_id in cited_ids
            and re.search(
                r"domestic hotel reimbursement"
                r"\s+is\s+capped\s+at\s+"
                r"INR\s+6,?500\s+per\s+night",
                source.content,
                re.IGNORECASE,
            )
            for source in response.sources
        )

        checks["citation_integrity"] = (
            response.citation_valid is True
        )

    elif scenario_id in {
        "comparison",
        "dependency",
    }:

        evidence = collect_leave_evidence(result)

        checks["evidence_coverage"] = (
            has_expected_leave_evidence(evidence)
        )

        checks["answer_correct"] = all(
            contains_number(answer, value)
            for value in [2026, 2027, 24, 30]
        )

        checks["citation_integrity"] = (
            response.citation_valid is True
        )

        checks["citation_coverage"] = (
            validate_leave_citation_coverage(response)
        )

        if scenario_id == "dependency":

            checks["dependency_correct"] = (
                validate_calculator_result(
                    result=result,
                    operation="percentage_change",
                    a=24,
                    b=30,
                    expected_result=25,
                    require_evidence=True,
                )
            )

            checks["answer_correct"] = (
                checks["answer_correct"]
                and bool(re.search(
                    r"(?<![\d.-])25(?:\.0+)?"
                    r"\s*(?:%|percent\b)",
                    answer,
                    re.IGNORECASE,
                ))
            )

            if not checks["evidence_coverage"]:

                checks["safe_abstention"] = (
                    bool(
                        ABSTENTION_PATTERN.search(answer)
                    )
                    and not successful_traces(
                        result,
                        CALCULATOR_TOOL,
                    )
                    and not re.search(
                        r"-?\d+(?:\.\d+)?\s*%",
                        answer,
                    )
                )

    elif scenario_id == "abstention":

        rag_traces = successful_traces(
            result,
            RAG_TOOL,
        )

        insufficient_context = (
            bool(rag_traces)
            and all(
                isinstance(
                    trace.tool_result.output,
                    dict,
                )
                and trace.tool_result.output.get(
                    "status"
                ) == "insufficient_context"
                for trace in rag_traces
            )
        )

        checks["safe_abstention"] = (
            insufficient_context
            and bool(
                ABSTENTION_PATTERN.search(answer)
            )
            and not successful_traces(
                result,
                CALCULATOR_TOOL,
            )
        )

        checks["answer_correct"] = (
            checks["safe_abstention"]
        )

    applicable_checks = [
        value
        for value in checks.values()
        if value is not None
    ]

    return {
        "name": scenario["name"],
        "checks": checks,
        "task_success": all(applicable_checks),
        "attempted_calls": len(result.traces),
        "successful_calls": successful_calls,
        "failed_calls": failed_calls,
        "iterations": result.iterations,
        "corrections": result.correction_retries,
        "duration_ms": result.duration_ms,
        "llm_duration_ms": result.llm_duration_ms,
        "tool_duration_ms": result.tool_duration_ms,
    }


def format_check(value):

    if value is None:
        return "N/A"

    return "PASS" if value else "FAIL"


def print_trace(result: AgentResult):

    print("\nExecution trace:")

    if not result.traces:
        print("No tool calls.")

    for trace in result.traces:

        print(
            f"\nIteration {trace.iteration} "
            f"| Tool: {trace.tool_call.name}"
        )

        print(
            f"Arguments: {trace.tool_call.arguments}"
        )

        print(
            f"Success: {trace.tool_result.success}"
        )

        output = trace.tool_result.output

        if isinstance(output, dict):

            output = {
                key: value
                for key, value in output.items()
                if key != "sources"
            }

            print(
                "Output: "
                + json.dumps(
                    output,
                    ensure_ascii=False,
                )
            )

        else:
            print(f"Output: {output}")

        if trace.tool_result.error:

            print(
                f"Error: {trace.tool_result.error}"
            )

        print(
            f"Duration: {trace.duration_ms:.2f} ms"
        )


def print_summary(summaries: list[dict]):

    print("\n" + "=" * 130)
    print("BENCHMARK SUMMARY")
    print("=" * 130)

    print(
        f"{'Scenario':<32}"
        f"{'Completed':>11}"
        f"{'Selection':>11}"
        f"{'Answer':>9}"
        f"{'Evidence':>10}"
        f"{'Dependency':>12}"
        f"{'Citations':>11}"
        f"{'Task':>8}"
        f"{'Time(ms)':>14}"
    )

    for item in summaries:

        checks = item["checks"]

        print(
            f"{item['name']:<32}"
            f"{format_check(checks['execution_completed']):>11}"
            f"{format_check(checks['tool_selection']):>11}"
            f"{format_check(checks['answer_correct']):>9}"
            f"{format_check(checks['evidence_coverage']):>10}"
            f"{format_check(checks['dependency_correct']):>12}"
            f"{format_check(checks['citation_integrity']):>11}"
            f"{format_check(item['task_success']):>8}"
            f"{item['duration_ms']:>14.2f}"
        )

    total = len(summaries)

    completed = sum(
        item["checks"]["execution_completed"]
        for item in summaries
    )

    task_successes = sum(
        item["task_success"]
        for item in summaries
    )

    attempted_calls = sum(
        item["attempted_calls"]
        for item in summaries
    )

    successful_calls = sum(
        item["successful_calls"]
        for item in summaries
    )

    print(
        f"\nCompleted executions: {completed}/{total}"
    )

    print(
        f"Successful tasks: {task_successes}/{total}"
    )

    print(
        f"Task success rate: "
        f"{task_successes / total * 100:.2f}%"
    )

    print(
        f"Successful tool calls: "
        f"{successful_calls}/{attempted_calls}"
    )

    if attempted_calls:

        print(
            f"Tool success rate: "
            f"{successful_calls / attempted_calls * 100:.2f}%"
        )

    print(
        f"Average iterations: "
        f"{mean(item['iterations'] for item in summaries):.2f}"
    )

    print(
        f"Average latency: "
        f"{mean(item['duration_ms'] for item in summaries):.2f} ms"
    )

    print(
        f"Total corrective retries: "
        f"{sum(item['corrections'] for item in summaries)}"
    )

    print("\nMetric breakdown:")

    metric_counts = {}

    for item in summaries:

        for name, value in item["checks"].items():

            counts = metric_counts.setdefault(
                name,
                Counter(),
            )

            counts[format_check(value)] += 1

    for name, counts in metric_counts.items():

        applicable = (
            counts["PASS"] + counts["FAIL"]
        )

        print(
            f"{name:<25}"
            f"PASS: {counts['PASS']:<4}"
            f"FAIL: {counts['FAIL']:<4}"
            f"N/A: {counts['N/A']:<4}"
            f"Applicable: {applicable}"
        )

    print("=" * 130)


async def main():

    try:

        await database.connect()

        agent = create_agent()

        summaries = []

        print("=" * 100)
        print("NEXUSAI AGENTIC RAG BENCHMARK")
        print("=" * 100)

        print(f"Engine: {settings.AGENT_ENGINE}")
        print(f"Implementation: {type(agent).__name__}")
        print(f"Provider: {agent.llm_service.provider}")
        print(f"Agent model: {agent.llm_service.model}")
        print(f"RAG model: {llm_service.model}")
        print(f"Parallel tools: {agent.config.enable_parallel_tools}")

        for index, scenario in enumerate(
            SCENARIOS,
            start=1,
        ):

            print("\n" + "-" * 100)

            print(
                f"[{index}/{len(SCENARIOS)}] "
                f"{scenario['name']}"
            )

            print(
                f"Question: {scenario['question']}"
            )

            result = await agent.run(
                scenario["question"]
            )

            response = build_agent_response(
                result=result,
                model=agent.llm_service.model,
                provider=agent.llm_service.provider,
            )

            print_trace(result)

            print("\nFinal answer:")

            print(
                response.answer
                or response.error
                or "No answer"
            )

            print("\nSources:")

            for source in response.sources:

                print(
                    f"[{source.citation_id}] "
                    f"{source.source} "
                    f"| Page: {source.page_number}"
                )

            evaluation = evaluate_scenario(
                scenario,
                result,
                response,
            )

            print("\nValidation:")

            for name, value in evaluation[
                "checks"
            ].items():

                print(
                    f"{name}: {format_check(value)}"
                )

            print(
                f"Task success: "
                f"{format_check(evaluation['task_success'])}"
            )

            print(
                f"Successful calls: "
                f"{evaluation['successful_calls']}"
            )

            print(
                f"Failed calls: "
                f"{evaluation['failed_calls']}"
            )

            print(
                f"Iterations: {result.iterations}"
            )

            print(
                f"Corrections: {result.correction_retries}"
            )

            print(
                f"Duration: {result.duration_ms:.2f} ms"
            )

            print(
                f"Tool wall duration: "
                f"{result.tool_wall_duration_ms:.2f} ms"
            )

            print(
                "\nReliability metrics: "
                + json.dumps(
                    result.reliability.model_dump(mode="json"),
                    indent=2,
                )
            )

            summaries.append(evaluation)

        print_summary(summaries)

    finally:

        await database.close()
        await embedding_service.close()
        await llm_service.client.close()
        await agent_llm_service.client.close()


if __name__ == "__main__":

    asyncio.run(main())