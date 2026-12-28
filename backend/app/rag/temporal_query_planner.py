"""Conservative clause-level planning for explicitly structured mixed queries."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from backend.app.rag.metadata_filters import MetadataFilters
    from backend.app.rag.temporal_query_resolver import TemporalQueryResolver


class TemporalPlanningError(ValueError):
    """The question cannot be split without losing temporal scope."""


@dataclass(frozen=True)
class TemporalSearchUnit:
    query: str
    filters: MetadataFilters | None

    @property
    def label(self) -> str:
        if self.filters is None:
            return self.query

        target = self.filters
        period = (
            str(target.effective_on)
            if target.effective_on is not None
            else f"{target.period_start} to {target.period_end}"
        )
        return f"{self.query} [{target.document_family}: {period}]"


# Split only explicit independent question/action clauses; don't split a bare
# conjunction in a comparison like "2026 and 2027" or "leave and carry-forward".
_CUE = (
    r"(?:what|when|where|which|who|why|how|whether|can|could|does|do|"
    r"is|are|explain|describe|compare|tell|give)"
)

_BOUNDARY = re.compile(
    rf"(?:\s*;\s*|(?<=\?)\s+|\s*,\s*(?:and\s+)?(?={_CUE}\b)"
    rf"|\s+and\s+(?={_CUE}\b))",
    re.IGNORECASE,
)

_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")

_DEPENDENT = re.compile(
    r"\b(?:what about|that policy|this policy|same policy|the other version|"
    r"carry[- ]forward|it|its|these|those)\b",
    re.IGNORECASE,
)

# A leading date qualifier can be separated from its subject by the comma
# after the year, e.g. "As of December 16, 2026, what leave applies?"
_LEADING_DATE_CONTEXT = re.compile(
    r"^\s*(?:as\s+of|effective\s+as\s+of)\b",
    re.IGNORECASE,
)


def _split_clauses(question: str) -> list[str]:
    return [
        clause.strip(" ,;")
        for clause in _BOUNDARY.split(question.strip())
        if clause.strip(" ,;")
    ]


def _merge_leading_date_context(
    clauses: list[str],
) -> list[str]:
    """Attach a leading date-only qualifier to the question it scopes."""
    if len(clauses) < 2:
        return clauses

    first = clauses[0]

    if (
        _LEADING_DATE_CONTEXT.search(first)
        and _YEAR.search(first)
    ):
        return [f"{first}, {clauses[1]}", *clauses[2:]]

    return clauses


def plan_temporal_searches(
    question: str,
    original_targets: tuple[MetadataFilters, ...],
    resolver: TemporalQueryResolver | None,
    max_units: int = 4,
) -> tuple[TemporalSearchUnit, ...]:
    """Keep temporal filters local to independent clauses.

    Whole-query targets are retained as a cross-check. Ambiguous shared dates,
    referential clauses, or too many independent search units fail closed rather
    than silently assigning current dates or dropping parts of the question.
    """
    if max_units <= 0:
        raise ValueError("max_units must be positive")

    if not original_targets:
        raise TemporalPlanningError("No temporal targets to plan")

    clauses = _merge_leading_date_context(_split_clauses(question))

    if resolver is None or len(clauses) <= 1:
        if len(original_targets) > max_units:
            raise TemporalPlanningError("Too many temporal search units")

        return tuple(
            TemporalSearchUnit(question, target)
            for target in original_targets
        )

    units = []
    temporal_targets = []

    for clause in clauses:
        try:
            targets = resolver.resolve(clause)
        except ValueError as error:
            raise TemporalPlanningError(str(error)) from error

        if targets:
            for target in targets:
                units.append(TemporalSearchUnit(clause, target))

                if target not in temporal_targets:
                    temporal_targets.append(target)
        else:
            # Don't send an ambiguous temporal follow-up to unfiltered search.
            if _YEAR.search(clause) or _DEPENDENT.search(clause):
                raise TemporalPlanningError(
                    "Cannot establish temporal scope for independent clause: "
                    f"{clause}"
                )

            units.append(TemporalSearchUnit(clause, None))

    if (
        any(target not in temporal_targets for target in original_targets)
        or any(target not in original_targets for target in temporal_targets)
    ):
        raise TemporalPlanningError(
            "Clause-local temporal targets disagree with the original question"
        )

    if len(units) > max_units:
        raise TemporalPlanningError("Too many independent search units")

    return tuple(units)
