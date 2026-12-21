import pytest

from backend.evaluation.agent_evaluator import (
    validate_answer_labels,
)


@pytest.mark.parametrize(
    "answer,expected",
    [
        (
            "Result: 37 multiplied by 19 equals 703.",
            703,
        ),
        (
            "Result: The quantity increased by 25% "
            "from an original value of 80 "
            "to a new value of 100.",
            25,
        ),
        (
            "Result: 23 multiplied by 17 is 391. "
            "The previous claim of 400 was incorrect.",
            391,
        ),
        (
            "Result: 703.",
            703,
        ),
    ],
)
def test_valid_natural_language_answers(
    answer,
    expected,
):

    assert validate_answer_labels(
        answer,
        {"Result": expected},
    )


@pytest.mark.parametrize(
    "answer,expected",
    [
        (
            "Result: 95. The expected value is 96.",
            96,
        ),
        (
            "Result: 96. The answer is 95.",
            96,
        ),
        (
            "Result: 37 multiplied by 19 equals 704.",
            703,
        ),
        (
            "Result: 703 is incorrect.",
            703,
        ),
        (
            "Result: 37 multiplied by 703.",
            703,
        ),
    ],
)
def test_invalid_or_ambiguous_answers(
    answer,
    expected,
):

    assert not validate_answer_labels(
        answer,
        {"Result": expected},
    )