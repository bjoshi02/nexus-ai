from datetime import date

import pytest

from backend.app.rag.temporal_query_resolver import (
    TemporalQueryResolver,
)


TODAY = date(2026, 12, 22)


@pytest.fixture
def resolver():

    return TemporalQueryResolver(
        family_aliases={
            "leave_policy": [
                "annual leave",
                "leave policy",
                "vacation entitlement",
            ],
            "travel_policy": [
                "travel policy",
                "travel reimbursement",
            ],
        },
    )


def test_current_entitlement(resolver):

    result = resolver.resolve(
        "What is my annual leave entitlement?",
        today=TODAY,
    )

    assert len(result) == 1
    assert result[0].document_family == "leave_policy"
    assert result[0].effective_on == TODAY


def test_explicit_year(resolver):

    result = resolver.resolve(
        "What was my annual leave in 2025?",
        today=TODAY,
    )

    assert result[0].period_start == date(2025, 1, 1)

    assert result[0].period_end == date(2026, 1, 1)


@pytest.mark.parametrize(
    "query",
    [
        "What was my annual leave on 2026-06-01?",
        "What was my annual leave on June 1, 2026?",
        "What was my annual leave on 1 June 2026?",
    ],
)
def test_explicit_date(resolver, query):

    result = resolver.resolve(query, today=TODAY)

    assert len(result) == 1

    assert result[0].effective_on == date(2026, 6, 1)


def test_month_period(resolver):

    result = resolver.resolve(
        "Annual leave policy in June 2026",
        today=TODAY,
    )

    assert result[0].period_start == date(2026, 6, 1)

    assert result[0].period_end == date(2026, 7, 1)


def test_december_period(resolver):

    result = resolver.resolve(
        "Annual leave policy in December 2026",
        today=TODAY,
    )

    assert result[0].period_end == date(2027, 1, 1)


@pytest.mark.parametrize(
    "expression, expected_year",
    [
        ("this year", 2026),
        ("last year", 2025),
        ("previous year", 2025),
        ("next year", 2027),
    ],
)
def test_relative_year(
    resolver,
    expression,
    expected_year,
):

    result = resolver.resolve(
        f"What is the annual leave policy {expression}?",
        today=TODAY,
    )

    assert result[0].period_start == date(
        expected_year, 1, 1
    )


def test_comparison_years(resolver):

    result = resolver.resolve(
        "Compare annual leave in 2026 and 2027",
        today=TODAY,
    )

    assert len(result) == 2

    assert result[0].period_start == date(2026, 1, 1)

    assert result[1].period_start == date(2027, 1, 1)


def test_preserve_comparison_order(resolver):

    result = resolver.resolve(
        "Compare annual leave in 2027 and 2026",
        today=TODAY,
    )

    assert result[0].period_start.year == 2027

    assert result[1].period_start.year == 2026


def test_duplicate_periods(resolver):

    result = resolver.resolve(
        "Compare annual leave in 2026 with 2026",
        today=TODAY,
    )

    assert len(result) == 1


def test_non_temporal_query(resolver):

    assert resolver.resolve(
        "Explain Java inheritance",
        today=TODAY,
    ) == ()


def test_non_temporal_query_with_year(resolver):

    assert resolver.resolve(
        "Explain Java features released in 2026",
        today=TODAY,
    ) == ()


def test_invalid_date(resolver):

    with pytest.raises(ValueError):

        resolver.resolve(
            "Annual leave on 2026-02-30",
            today=TODAY,
        )


def test_multiple_document_families(resolver):

    with pytest.raises(ValueError):

        resolver.resolve(
            "Compare annual leave and travel policy",
            today=TODAY,
        )


def test_continuous_year_range(resolver):

    with pytest.raises(ValueError):

        resolver.resolve(
            "Annual leave from 2025 to 2027",
            today=TODAY,
        )


def test_maximum_targets():

    resolver = TemporalQueryResolver(
        family_aliases={
            "leave_policy": ["annual leave"],
        },
        max_targets=2,
    )

    with pytest.raises(ValueError):

        resolver.resolve(
            "Compare annual leave in 2025, 2026 and 2027",
            today=TODAY,
        )


def test_empty_query(resolver):

    assert resolver.resolve("") == ()