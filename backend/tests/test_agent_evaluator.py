import json

from backend.app.agents.models import (
    ToolCall,
    ToolResult,
)

from backend.app.agents.state import (
    AgentResult,
    AgentStatus,
    ToolExecutionTrace,
)

from backend.evaluation.agent_evaluator import (
    evaluate_agent,
    validate_answer_labels,
)


def make_trace(
    operation,
    a,
    b,
    result,
    iteration=1,
    success=True,
    name="calculator",
):

    call_id = f"call_{iteration}_{operation}"

    return ToolExecutionTrace(
        iteration=iteration,
        tool_call=ToolCall(
            id=call_id,
            name=name,
            arguments=json.dumps({
                "operation": operation,
                "a": a,
                "b": b,
            }),
        ),
        tool_result=ToolResult(
            tool_call_id=call_id,
            tool_name=name,
            success=success,
            output={
                "result": result
            },
        ),
        duration_ms=1.0,
    )


def make_result(
    traces,
    answer="Result: 96",
    corrections=0,
):

    return AgentResult(
        question="Test calculation",
        answer=answer,
        status=AgentStatus.COMPLETED,
        iterations=max(
            [trace.iteration for trace in traces],
            default=1,
        ),
        total_tool_calls=len(traces),
        correction_retries=corrections,
        traces=traces,
        duration_ms=100,
        llm_duration_ms=90,
        tool_duration_ms=10,
    )


def single_case():

    return {
        "id": "test",
        "category": "core",
        "expected_tools": ["calculator"],
        "answer_labels": {
            "Result": 96,
        },
        "calculator_steps": [
            {
                "operation": "multiply",
                "a": 12,
                "b": 8,
                "result": 96,
            },
        ],
    }


def dependent_case():

    case = single_case()

    case["ordered_steps"] = True

    case["answer_labels"] = {
        "Result": 24,
    }

    case["calculator_steps"].append({
        "operation": "percentage_of",
        "a": 96,
        "b": 25,
        "result": 24,
    })

    return case


def test_correct_calculation():

    result = make_result([
        make_trace("multiply", 12, 8, 96)
    ])

    evaluation = evaluate_agent(
        single_case(),
        result,
    )

    assert evaluation["task_success"]
    assert evaluation["first_pass_success"]
    assert evaluation["argument_accuracy"] == 1.0


def test_wrong_final_answer():

    result = make_result(
        [
            make_trace("multiply", 12, 8, 96)
        ],
        answer="Result: 95",
    )

    evaluation = evaluate_agent(
        single_case(),
        result,
    )

    assert not evaluation["task_success"]

    assert not evaluation["checks"]["answer_correct"]


def test_wrong_tool_arguments():

    result = make_result([
        make_trace("multiply", 16, 6, 96)
    ])

    evaluation = evaluate_agent(
        single_case(),
        result,
    )

    assert evaluation["argument_accuracy"] == 0

    assert not evaluation["task_success"]


def test_wrong_tool_result():

    result = make_result([
        make_trace("multiply", 12, 8, 95)
    ])

    evaluation = evaluate_agent(
        single_case(),
        result,
    )

    assert evaluation["argument_accuracy"] == 1.0

    assert evaluation["calculator_result_accuracy"] == 0

    assert not evaluation["task_success"]


def test_correct_dependency_order():

    result = make_result(
        [
            make_trace(
                "multiply", 12, 8, 96,
                iteration=1,
            ),
            make_trace(
                "percentage_of", 96, 25, 24,
                iteration=2,
            ),
        ],
        answer="Result: 24",
    )

    evaluation = evaluate_agent(
        dependent_case(),
        result,
    )

    assert evaluation["task_success"]

    assert evaluation["checks"]["dependency_order"]


def test_reversed_dependency_order():

    result = make_result(
        [
            make_trace(
                "percentage_of", 96, 25, 24,
                iteration=1,
            ),
            make_trace(
                "multiply", 12, 8, 96,
                iteration=2,
            ),
        ],
        answer="Result: 24",
    )

    evaluation = evaluate_agent(
        dependent_case(),
        result,
    )

    assert not evaluation["task_success"]

    assert not evaluation["checks"]["dependency_order"]


def test_dependent_calls_in_same_iteration():

    result = make_result(
        [
            make_trace(
                "multiply", 12, 8, 96,
                iteration=1,
            ),
            make_trace(
                "percentage_of", 96, 25, 24,
                iteration=1,
            ),
        ],
        answer="Result: 24",
    )

    evaluation = evaluate_agent(
        dependent_case(),
        result,
    )

    assert not evaluation["checks"]["dependency_order"]


def test_recovered_execution_not_first_pass():

    result = make_result(
        [
            make_trace(
                "multiply", 12, 8, None,
                success=False,
            ),
            make_trace(
                "multiply", 12, 8, 96,
                iteration=2,
            ),
        ],
        corrections=1,
    )

    evaluation = evaluate_agent(
        single_case(),
        result,
    )

    assert evaluation["task_success"]

    assert not evaluation["first_pass_success"]

    assert evaluation["unmatched_calculator_attempts"] == 1


def test_unexpected_tool_detected():

    result = make_result([
        make_trace("multiply", 12, 8, 96),
        make_trace(
            "lookup",
            0,
            0,
            0,
            name="search_knowledge_base",
        ),
    ])

    evaluation = evaluate_agent(
        single_case(),
        result,
    )

    assert not evaluation["checks"]["tool_selection"]

    assert not evaluation["task_success"]


def test_answer_label_validation():

    assert validate_answer_labels(
        "**Product: 1,000**\nQuotient: 12",
        {
            "Product": 1000,
            "Quotient": 12,
        },
    )

    assert not validate_answer_labels(
        "2026: 30\n2027: 24",
        {
            "2026": 24,
            "2027": 30,
        },
    )

    assert not validate_answer_labels(
        "Result: 96\nResult: 95",
        {
            "Result": 96,
        },
    )