from datetime import date

import pytest

from backend.app.rag.temporal_query_planner import (
    TemporalPlanningError,
    plan_temporal_searches,
)
from backend.app.rag.temporal_query_resolver import TemporalQueryResolver


@pytest.fixture
def resolver():
    return TemporalQueryResolver(
        {
            "leave_policy": [
                "annual leave",
                "leave policy",
            ],
        }
    )


@pytest.mark.parametrize(
    "query",
    [
        (
            "As of December 16, 2026, "
            "what annual leave entitlement applies to employees?"
        ),
        (
            "As of 16 December 2026, "
            "what annual leave entitlement applies to employees?"
        ),
        (
            "As of 2026-12-16, "
            "what annual leave entitlement applies to employees?"
        ),
    ],
)
def test_leading_explicit_date_context_applies_to_following_question(
    resolver,
    query,
):
    original_targets = resolver.resolve(
        query,
        today=date(2026, 12, 28),
    )

    units = plan_temporal_searches(
        question=query,
        original_targets=original_targets,
        resolver=resolver,
    )

    assert len(units) == 1
    assert units[0].filters.document_family == "leave_policy"
    assert units[0].filters.effective_on == date(2026, 12, 16)
    assert "annual leave" in units[0].query.lower()
    assert query.split(", what")[0] in units[0].query


def test_leading_date_context_does_not_use_current_date(
    resolver,
):
    query = (
        "As of December 16, 2026, "
        "what annual leave entitlement applies to employees?"
    )

    original_targets = resolver.resolve(
        query,
        today=date(2026, 12, 28),
    )

    units = plan_temporal_searches(
        question=query,
        original_targets=original_targets,
        resolver=resolver,
    )

    assert units[0].filters.effective_on != date(2026, 12, 28)
    assert units[0].filters.effective_on == date(2026, 12, 16)


def test_ambiguous_temporal_followup_still_fails_closed(
    resolver,
):
    original_targets = resolver.resolve(
        "Compare annual leave in 2026 and 2027",
        today=date(2026, 12, 28),
    )

    with pytest.raises(TemporalPlanningError):
        plan_temporal_searches(
            question="Annual leave in 2026 and what about 2027?",
            original_targets=original_targets,
            resolver=resolver,
        )


def test_simple_year_comparison_still_creates_two_units(
    resolver,
):
    query = "Compare annual leave in 2026 and 2027"

    original_targets = resolver.resolve(
        query,
        today=date(2026, 12, 28),
    )

    units = plan_temporal_searches(
        question=query,
        original_targets=original_targets,
        resolver=resolver,
    )

    assert len(units) == 2
    assert {
        unit.filters.period_start.year
        for unit in units
    } == {2026, 2027}
