import json

import pytest

from unittest.mock import AsyncMock
from types import SimpleNamespace

from backend.evaluation.answer_evaluator import (
    AnswerEvaluator,
)


@pytest.fixture
def llm():

    return AsyncMock()


@pytest.fixture
def evaluator(llm):

    return AnswerEvaluator(
        llm_service=llm,
    )


@pytest.fixture
def sources():

    return [
        SimpleNamespace(
            reference_id=1,
            source="employee_policy.txt",
            content=(
                "Employees receive 24 annual leaves."
            ),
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

    llm.generate_response.return_value = (
        json.dumps(judge_response)
    )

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

    llm.generate_response.assert_awaited_once()


@pytest.mark.asyncio
async def test_invalid_citation(
    evaluator,
    llm,
    sources,
    judge_response,
):

    llm.generate_response.return_value = (
        json.dumps(judge_response)
    )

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

    llm.generate_response.return_value = (
        json.dumps(judge_response)
    )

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

    llm.generate_response.return_value = (
        json.dumps(judge_response)
    )

    result = await evaluator.evaluate(
        question="What is the CEO's salary?",
        expected_answer="Insufficient information.",
        answer=evaluator.ABSTENTION_ANSWER,
        sources=[],
        answerable=False,
    )

    assert result.abstained
    assert result.abstention_correct
    assert result.citations_valid
    assert result.faithfulness is None
    assert result.citation_support is None


@pytest.mark.asyncio
async def test_incorrect_abstention(
    evaluator,
    llm,
    sources,
    judge_response,
):

    llm.generate_response.return_value = (
        json.dumps(judge_response)
    )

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

    llm.generate_response.return_value = (
        "Invalid JSON response"
    )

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
def test_invalid_scores(
    evaluator,
    value,
):

    with pytest.raises(ValueError):

        evaluator._validate_score(
            value,
            "faithfulness",
        )