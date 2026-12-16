import pytest

from backend.app.rag.citation_validator import (
    CitationValidator,
)


@pytest.fixture
def validator():

    return CitationValidator()


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("Answer [1]", [1]),
        ("Answer [1][2]", [1, 2]),
        ("Answer [1], [2]", [1, 2]),
        ("Answer [1, 2, 3]", [1, 2, 3]),
        ("Answer [1] again [1]", [1, 1]),
        ("Answer without citations", []),
        ("Answer [0]", [0]),
    ],
)
def test_extract_citations(
    validator,
    answer,
    expected,
):

    assert (
        validator.extract_citations(answer)
        == expected
    )


def test_valid_citations(validator):

    result = validator.validate(
        answer="Employees receive 24 leaves [1][2].",
        available_ids=[1, 2, 3],
    )

    assert result.is_valid
    assert result.valid_ids == (1, 2)
    assert result.invalid_ids == ()
    assert result.citation_validity == 1.0


def test_invalid_citations(validator):

    result = validator.validate(
        answer="Employees receive 24 leaves [1][5].",
        available_ids=[1, 2],
    )

    assert not result.is_valid
    assert result.invalid_ids == (5,)
    assert result.citation_validity == 0.5


def test_missing_citations(validator):

    result = validator.validate(
        answer="Employees receive 24 leaves.",
        available_ids=[1, 2],
    )

    assert not result.is_valid
    assert result.missing_citations
    assert result.citation_validity is None


def test_optional_citations(validator):

    result = validator.validate(
        answer="Insufficient information.",
        available_ids=[1, 2],
        require_citations=False,
    )

    assert result.is_valid
    assert not result.missing_citations


def test_empty_answer(validator):

    result = validator.validate(
        answer="",
        available_ids=[1],
        require_citations=False,
    )

    assert not result.is_valid


def test_no_available_sources(validator):

    result = validator.validate(
        answer="Some information [1].",
        available_ids=[],
    )

    assert not result.is_valid
    assert result.invalid_ids == (1,)


def test_duplicate_citations(validator):

    result = validator.validate(
        answer="Claim [1]. Another claim [1][5].",
        available_ids=[1],
    )

    assert result.cited_ids == (1, 1, 5)

    assert result.citation_validity == pytest.approx(
        2 / 3
    )