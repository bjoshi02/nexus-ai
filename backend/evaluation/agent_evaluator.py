import json
import math
import re

from backend.app.agents.state import (
    AgentResult,
    ToolExecutionTrace,
)


CALCULATOR = "calculator"

CITATION_PATTERN = re.compile(
    r"\[[A-Za-z0-9]+:\d+\]"
)

NUMBER = r"[+-]?\d+(?:\.\d+)?"

NUMBER_END = r"(?![\d,]|\.\d)"

CONCLUSION_PATTERN = re.compile(
    rf"(?:\bequals\b|\bis\b|\bamounts\s+to\b|"
    rf"\bincreased\s+by\b|\bincrease\s+of\b|=)"
    rf"\s*({NUMBER}){NUMBER_END}",
    re.IGNORECASE,
)

ARITHMETIC_PATTERN = re.compile(
    r"^\s*(?:multiplied\s+by|divided\s+by|"
    r"times\b|plus\b|minus\b|[×÷*+/-])",
    re.IGNORECASE,
)

INVALIDATED_VALUE_PATTERN = re.compile(
    rf"({NUMBER}){NUMBER_END}\s+"
    r"(?:is|was)\s+"
    r"(?:incorrect|wrong|not\s+correct)",
    re.IGNORECASE,
)


def numeric_equal(actual, expected) -> bool:

    try:
        if isinstance(actual, bool):
            return False

        return math.isclose(
            float(actual),
            float(expected),
            rel_tol=1e-9,
            abs_tol=1e-7,
        )

    except (
        ValueError,
        TypeError,
        OverflowError,
    ):
        return False


def extract_result_values(text: str) -> list[float]:

    values = [
        float(match.group(1))
        for match in
        CONCLUSION_PATTERN.finditer(text)
    ]

    prefix = re.match(
        rf"\s*({NUMBER}){NUMBER_END}",
        text,
    )

    if prefix:

        remaining = text[prefix.end():]

        is_operand = bool(
            ARITHMETIC_PATTERN.match(
                remaining
            )
        )

        if not is_operand:

            values.insert(
                0,
                float(prefix.group(1)),
            )

    return values


def validate_answer_labels(
    answer: str,
    expected_labels: dict,
) -> bool:

    normalized = CITATION_PATTERN.sub("", answer)

    normalized = (
        normalized
        .replace("**", "")
        .replace("`", "")
    )

    normalized = re.sub(
        r"(?<=\d),(?=\d{3}\b)",
        "",
        normalized,
    )

    for label, expected in expected_labels.items():

        pattern = (
            rf"^[ \t]*(?:[-*][ \t]*)?"
            rf"{re.escape(label)}[ \t]*:"
            r"[ \t]*(.*)$"
        )

        matching_lines = re.findall(
            pattern,
            normalized,
            re.MULTILINE | re.IGNORECASE,
        )

        if not matching_lines:

            return False

        for line in matching_lines:

            values = extract_result_values(
                line
            )

            if not values:

                return False

            if not all(
                numeric_equal(value, expected)
                for value in values
            ):

                return False

            invalidated_values = (
                INVALIDATED_VALUE_PATTERN.findall(
                    line
                )
            )

            if any(
                numeric_equal(value, expected)
                for value in invalidated_values
            ):

                return False

    return True


def matches_calculator_step(
    trace: ToolExecutionTrace,
    expected: dict,
    require_result: bool = True,
) -> bool:

    if trace.tool_call.name != CALCULATOR:

        return False

    try:
        arguments = json.loads(
            trace.tool_call.arguments
        )
    except (TypeError, ValueError):
        return False

    if not isinstance(arguments, dict):

        return False

    arguments_valid = (
        arguments.get("operation")
        == expected["operation"]
        and numeric_equal(
            arguments.get("a"), expected["a"]
        )
        and numeric_equal(
            arguments.get("b"), expected["b"]
        )
    )

    if not arguments_valid:

        return False

    if not require_result:

        return True

    output = trace.tool_result.output

    return (
        trace.tool_result.success
        and isinstance(output, dict)
        and numeric_equal(
            output.get("result"),
            expected["result"],
        )
    )


def count_matched_steps(
    traces: list[ToolExecutionTrace],
    expected_steps: list[dict],
    require_result: bool = True,
) -> int:

    used_indices = set()

    matched = 0

    for step in expected_steps:

        for index, trace in enumerate(traces):

            if index in used_indices:
                continue

            if matches_calculator_step(
                trace,
                step,
                require_result=require_result,
            ):

                used_indices.add(index)
                matched += 1
                break

    return matched


def validate_dependency_order(
    traces: list[ToolExecutionTrace],
    expected_steps: list[dict],
) -> bool:

    previous_iteration = -1

    for step in expected_steps:

        candidates = [
            trace.iteration
            for trace in traces
            if (
                trace.iteration > previous_iteration
                and matches_calculator_step(
                    trace,
                    step,
                )
            )
        ]

        if not candidates:

            return False

        previous_iteration = min(candidates)

    return True


def evaluate_agent(
    case: dict,
    result: AgentResult,
    response=None,
) -> dict:

    answer = result.answer or ""

    expected_tools = set(
        case.get("expected_tools", [])
    )

    attempted_tools = {
        trace.tool_call.name
        for trace in result.traces
    }

    successful_tools = {
        trace.tool_call.name
        for trace in result.traces
        if trace.tool_result.success
    }

    failed_calls = sum(
        not trace.tool_result.success
        for trace in result.traces
    )

    checks = {
        "execution_completed": result.success,
        "tool_selection": (
            successful_tools == expected_tools
            and attempted_tools.issubset(
                expected_tools
            )
        ),
        "answer_correct": bool(answer.strip()),
    }

    if case["category"] == "rag":

        if response is None:

            raise ValueError(
                "RAG evaluation requires an API response"
            )

        from backend.evaluation.agentic_rag_demo import (
            evaluate_scenario,
        )

        scenario = {
            **case,
            "expected_tools": expected_tools,
        }

        legacy = evaluate_scenario(
            scenario,
            result,
            response,
        )

        checks.update(
            legacy["checks"]
        )

    elif response is not None:

        if response.citation_valid is False:

            checks["citation_integrity"] = False

    required_text = case.get(
        "required_text", []
    )

    text_valid = all(
        re.search(
            rf"\b{re.escape(value)}\b",
            answer,
            re.IGNORECASE,
        )
        is not None
        for value in required_text
    )

    labels_valid = validate_answer_labels(
        answer,
        case.get("answer_labels", {}),
    )

    checks["answer_correct"] = (
        checks["answer_correct"]
        and text_valid
        and labels_valid
    )

    expected_steps = case.get(
        "calculator_steps", []
    )

    argument_matches = count_matched_steps(
        result.traces,
        expected_steps,
        require_result=False,
    )

    result_matches = count_matched_steps(
        result.traces,
        expected_steps,
        require_result=True,
    )

    calculator_attempts = sum(
        trace.tool_call.name == CALCULATOR
        for trace in result.traces
    )

    unmatched_calls = (
        calculator_attempts - result_matches
    )

    if expected_steps:

        checks["calculator_results"] = (
            result_matches == len(expected_steps)
        )

    if case.get("ordered_steps"):

        checks["dependency_order"] = (
            validate_dependency_order(
                result.traces,
                expected_steps,
            )
        )

    applicable_checks = [
        value
        for value in checks.values()
        if value is not None
    ]

    task_success = all(applicable_checks)

    reliability = result.reliability

    first_pass_success = (
        task_success
        and result.correction_retries == 0
        and failed_calls == 0
        and unmatched_calls == 0
        and reliability.simulated_tool_call_failures == 0
        and reliability.invalid_final_answer_failures == 0
        and reliability.tool_execution_contract_failures == 0
    )

    return {
        "checks": checks,
        "task_success": task_success,
        "first_pass_success": first_pass_success,
        "argument_accuracy": (
            argument_matches / len(expected_steps)
            if expected_steps
            else None
        ),
        "calculator_result_accuracy": (
            result_matches / len(expected_steps)
            if expected_steps
            else None
        ),
        "unmatched_calculator_attempts": (
            unmatched_calls
        ),
        "attempted_calls": len(result.traces),
        "failed_calls": failed_calls,
        "iterations": result.iterations,
        "corrections": result.correction_retries,
        "duration_ms": result.duration_ms,
        "llm_duration_ms": result.llm_duration_ms,
        "tool_duration_ms": result.tool_duration_ms,
        "tool_wall_duration_ms": (
            result.tool_wall_duration_ms
        ),
        "reliability": reliability.model_dump(
            mode="json"
        ),
    }