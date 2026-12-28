import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.evaluation.answer_evaluator import AnswerEvaluator


@pytest.fixture
def llm():
    return AsyncMock()


@pytest.fixture
def evaluator(llm):
    return AnswerEvaluator(llm_service=llm)


@pytest.fixture
def sources():
    return [
        SimpleNamespace(
            reference_id=1,
            source="employee_policy.txt",
            content="Employees receive 24 annual leaves.",
        )
    ]


@pytest.fixture
def judge_response():
    return {
        "faithfulness": 1.0,
        "correctness": 1.0,
        "relevance": 1.0,
        "citation_support": 1.0,
        "reasoning": "All claims are supported.",
    }


@pytest.mark.asyncio
async def test_evaluate_answer(
    evaluator,
    llm,
    sources,
    judge_response,
):
    llm.generate_response.return_value = json.dumps(judge_response)

    result = await evaluator.evaluate(
        question="How many annual leaves?",
        expected_answer="24 annual leaves.",
        answer="Employees receive 24 leaves [1].",
        sources=sources,
    )

    assert result.faithfulness == 1.0
    assert result.correctness == 1.0
    assert result.relevance == 1.0
    assert result.citation_support == 1.0
    assert result.citation_validity == 1.0
    assert result.citations_valid
    assert not result.abstained
    assert result.numeric_consistency == 1.0
    assert result.missing_numeric_facts == []

    llm.generate_response.assert_awaited_once()


@pytest.mark.asyncio
async def test_invalid_citation(
    evaluator,
    llm,
    sources,
    judge_response,
):
    llm.generate_response.return_value = json.dumps(judge_response)

    result = await evaluator.evaluate(
        question="How many annual leaves?",
        expected_answer="24 leaves.",
        answer="Employees receive 24 leaves [5].",
        sources=sources,
    )

    assert result.citation_validity == 0.0
    assert not result.citations_valid


@pytest.mark.asyncio
async def test_missing_citations(
    evaluator,
    llm,
    sources,
    judge_response,
):
    llm.generate_response.return_value = json.dumps(judge_response)

    result = await evaluator.evaluate(
        question="How many annual leaves?",
        expected_answer="24 leaves.",
        answer="Employees receive 24 leaves.",
        sources=sources,
    )

    assert result.missing_citations
    assert result.citation_validity is None
    assert result.citation_support is None


@pytest.mark.asyncio
async def test_correct_abstention(
    evaluator,
    llm,
    judge_response,
):
    llm.generate_response.return_value = json.dumps(judge_response)

    result = await evaluator.evaluate(
        question="What is the CEO's salary?",
        expected_answer=AnswerEvaluator.ABSTENTION_ANSWER,
        answer=evaluator.ABSTENTION_ANSWER,
        sources=[],
        answerable=False,
    )

    assert result.abstained
    assert result.abstention_correct
    assert result.citations_valid
    assert result.faithfulness is None
    assert result.citation_support is None
    assert result.numeric_consistency is None
    assert result.missing_numeric_facts == []


@pytest.mark.asyncio
async def test_incorrect_abstention(
    evaluator,
    llm,
    sources,
    judge_response,
):
    llm.generate_response.return_value = json.dumps(judge_response)

    result = await evaluator.evaluate(
        question="How many annual leaves?",
        expected_answer="24 leaves.",
        answer=evaluator.ABSTENTION_ANSWER,
        sources=sources,
        answerable=True,
    )

    assert result.abstained
    assert not result.abstention_correct


@pytest.mark.asyncio
async def test_invalid_json(
    evaluator,
    llm,
    sources,
):
    llm.generate_response.return_value = "Invalid JSON response"

    with pytest.raises(ValueError):
        await evaluator.evaluate(
            question="Question",
            expected_answer="Expected",
            answer="Answer [1]",
            sources=sources,
        )


@pytest.mark.asyncio
async def test_markdown_json(
    evaluator,
    llm,
    sources,
    judge_response,
):
    llm.generate_response.return_value = (
        "```json\n"
        + json.dumps(judge_response)
        + "\n```"
    )

    result = await evaluator.evaluate(
        question="Question",
        expected_answer="Expected",
        answer="Answer [1]",
        sources=sources,
    )

    assert result.correctness == 1.0


@pytest.mark.parametrize(
    "value",
    [-1, 1.5, "invalid", True, float("nan")],
)
def test_invalid_scores(evaluator, value):
    with pytest.raises(ValueError):
        evaluator._validate_score(value, "faithfulness")


def test_numeric_consistency_all_facts_present(evaluator):
    score, missing = evaluator._check_numeric_consistency(
        expected_answer=(
            "The 2026 policy provides 24 days and "
            "the 2027 policy provides 30 days, an increase of 6 days."
        ),
        generated_answer=(
            "There are 24 days in 2026 and 30 days in 2027, "
            "which is an increase of 6 days."
        ),
    )

    assert score == 1.0
    assert missing == []


def test_numeric_consistency_detects_missing_value(evaluator):
    score, missing = evaluator._check_numeric_consistency(
        expected_answer=(
            "The entitlement increases from 24 to 30 days, "
            "an increase of 6 days."
        ),
        generated_answer=(
            "The entitlement increases from 24 to 30 days, "
            "an increase of 5 days."
        ),
    )

    assert score == pytest.approx(2 / 3)
    assert missing == ["6"]


def test_numeric_consistency_ignores_citation_markers(evaluator):
    score, missing = evaluator._check_numeric_consistency(
        expected_answer="Employees receive 24 annual leaves.",
        generated_answer="Employees receive 24 annual leaves [1].",
    )

    assert score == 1.0
    assert missing == []


def test_numeric_consistency_supports_decimals_and_percentages(evaluator):
    score, missing = evaluator._check_numeric_consistency(
        expected_answer="The rate is 7.5% and the amount is 1,250.50.",
        generated_answer="The rate is 7.5% and the amount is 1250.50.",
    )

    assert score == 1.0
    assert missing == []


def test_numeric_consistency_distinguishes_percentage_from_number(evaluator):
    score, missing = evaluator._check_numeric_consistency(
        expected_answer="The rate is 7.5%.",
        generated_answer="The rate is 7.5.",
    )

    assert score == 0.0
    assert missing == ["7.5%"]


def test_numeric_consistency_returns_none_without_expected_numbers(evaluator):
    score, missing = evaluator._check_numeric_consistency(
        expected_answer="The knowledge base has insufficient information.",
        generated_answer="I cannot answer that question.",
    )

    assert score is None
    assert missing == []


def test_numeric_consistency_deduplicates_expected_values(evaluator):
    score, missing = evaluator._check_numeric_consistency(
        expected_answer=(
            "The policy provides 24 days in 2026 and 24 days in total."
        ),
        generated_answer=(
            "The policy provides 24 days in 2026."
        ),
    )

    assert score == 1.0
    assert missing == []


@pytest.mark.asyncio
async def test_numeric_diagnostics_do_not_override_llm_correctness(
    evaluator,
    llm,
    sources,
    judge_response,
):
    llm.generate_response.return_value = json.dumps(judge_response)

    result = await evaluator.evaluate(
        question="How many annual leaves?",
        expected_answer="Employees receive 24 annual leaves.",
        answer="Employees receive 20 annual leaves [1].",
        sources=sources,
    )

    # The deterministic diagnostic is independent.
    assert result.numeric_consistency == 0.0
    assert result.missing_numeric_facts == ["24"]

    # The LLM judge score remains separately available.
    assert result.correctness == 1.0


@pytest.mark.asyncio
async def test_correct_abstention_is_scored_deterministically(
    evaluator,
    llm,
):
    result = await evaluator.evaluate(
        question="What is the CEO's salary?",
        expected_answer=AnswerEvaluator.ABSTENTION_ANSWER,
        answer=AnswerEvaluator.ABSTENTION_ANSWER,
        sources=[],
        answerable=False,
    )

    assert result.abstained
    assert result.abstention_correct
    assert result.correctness == 1.0
    assert result.relevance == 1.0
    assert result.faithfulness is None
    assert result.citation_support is None

    llm.generate_response.assert_not_awaited()


@pytest.mark.asyncio
async def test_incorrect_abstention_is_scored_deterministically(
    evaluator,
    llm,
    sources,
):
    result = await evaluator.evaluate(
        question="How many annual leaves?",
        expected_answer="24 annual leaves.",
        answer=AnswerEvaluator.ABSTENTION_ANSWER,
        sources=sources,
        answerable=True,
    )

    assert result.abstained
    assert not result.abstention_correct
    assert result.correctness == 0.0
    assert result.relevance == 0.0

    llm.generate_response.assert_not_awaited()


@pytest.mark.parametrize(
    "answer,expected_score,expected_missing",
    [
        ( 
            "The carry-forward limits are 10 days in 2026 "
            "and 15 days in 2027. This is an increase of 5 days.",
            1.0,
            0,
        ),
        (
            "The carry-forward limits in 2026 and 2027 are "
            "10 days and 15 days, respectively.",
            2 / 3,
            1,
        ),
        (
            "The carry-forward limit is 15 days in 2026 "
            "and 10 days in 2027. It increases by 5 days.",
            1 / 3,
            2,
        ),
        (
            "The carry-forward limit is 10 days in 2026 "
            "and 15 days in 2027. It increases by 4 days.",
            2 / 3,
            1,
        ),
    ],
)
def test_structured_fact_scoring(
    evaluator,
    answer,
    expected_score,
    expected_missing,
):
    facts = [
        {
            "field": "carry_forward_days",
            "year": 2026,
            "value": 10,
        },
        {
            "field": "carry_forward_days",
            "year": 2027,
            "value": 15,
        },
        {
            "field": "carry_forward_days_change",
            "from_year": 2026,
            "to_year": 2027,
            "value": 5,
            "operation": "increase",
        },
    ]

    score, missing = evaluator._check_structured_facts(
        answer=answer,
        expected_facts=facts,
    )

    assert score == pytest.approx(expected_score)
    assert len(missing) == expected_missing


def test_structured_fact_scoring_for_annual_leave(evaluator):
    facts = [
        {
            "field": "annual_leave_days",
            "year": 2026,
            "value": 24,
        },
        {
            "field": "annual_leave_days",
            "year": 2027,
            "value": 30,
        },
        {
            "field": "annual_leave_days_change",
            "from_year": 2026,
            "to_year": 2027,
            "value": 6,
            "operation": "increase",
        },
    ]

    answer = (
        "In 2026, annual leave entitlement is 24 paid days. "
        "In 2027, annual leave entitlement is 30 paid days. "
        "This represents an increase of 6 days."
    )

    score, missing = evaluator._check_structured_facts(
        answer,
        facts,
    )

    assert score == 1.0
    assert missing == []


@pytest.mark.asyncio
async def test_structured_score_overrides_llm_correctness(
    evaluator,
    llm,
    sources,
    judge_response,
):
    llm.generate_response.return_value = json.dumps(
        {
            **judge_response,
            "correctness": 0.0,
        }
    )

    facts = [
        {
            "field": "carry_forward_days",
            "year": 2026,
            "value": 10,
        },
        {
            "field": "carry_forward_days",
            "year": 2027,
            "value": 15,
        },
        {
            "field": "carry_forward_days_change",
            "from_year": 2026,
            "to_year": 2027,
            "value": 5,
            "operation": "increase",
        },
    ]

    result = await evaluator.evaluate(
        question="Compare carry-forward limits in 2026 and 2027.",
        expected_answer=(
            "The carry-forward limit increases from "
            "10 days in 2026 to 15 days in 2027, "
            "an increase of 5 days."
        ),
        answer=(
            "The carry-forward limit is 10 days in 2026 "
            "and 15 days in 2027."
        ),
        sources=sources,
        expected_facts=facts,
    )

    assert result.structured_fact_score == pytest.approx(2 / 3)
    assert result.correctness == pytest.approx(2 / 3)
    assert len(result.missing_structured_facts) == 1
    assert result.relevance == 1.0


@pytest.mark.asyncio
async def test_no_structured_facts_preserves_llm_correctness(
    evaluator,
    llm,
    sources,
    judge_response,
):
    llm.generate_response.return_value = json.dumps(
        {
            **judge_response,
            "correctness": 0.75,
        }
    )

    result = await evaluator.evaluate(
        question="How many annual leaves?",
        expected_answer="24 annual leaves.",
        answer="Employees receive 24 leaves [1].",
        sources=sources,
    )

    assert result.correctness == 0.75
    assert result.structured_fact_score is None
    assert result.missing_structured_facts == []
