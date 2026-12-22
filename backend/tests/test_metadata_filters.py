from datetime import date

import pytest
from pydantic import ValidationError

from backend.app.models.document import (
    DocumentChunk,
    TemporalMetadata,
)

from backend.app.rag.metadata_filters import MetadataFilters

from backend.app.rag.retrieval_contracts import resolve_filters


@pytest.fixture
def policy_chunk():

    return DocumentChunk(
        id="chunk-1",
        document_id="document-1",
        file_id="file-1",
        content="Annual leave entitlement is 20 days.",
        source="leave_policy.pdf",
        page_number=1,
        chunk_index=0,
        document_family="leave_policy",
        version="2026",
        effective_from=date(2026, 1, 1),
        effective_to=date(2027, 1, 1),
    )


@pytest.fixture
def ordinary_chunk():

    return DocumentChunk(
        document_id="document-2",
        content="Java supports inheritance.",
        source="java.txt",
        chunk_index=0,
    )


@pytest.mark.parametrize(
    "target, expected",
    [
        (date(2025, 12, 31), False),
        (date(2026, 1, 1), True),
        (date(2026, 6, 1), True),
        (date(2026, 12, 31), True),
        (date(2027, 1, 1), False),
    ],
)
def test_effective_date_boundaries(
    policy_chunk,
    target,
    expected,
):

    assert policy_chunk.is_effective_on(target) == expected


def test_open_ended_policy():

    metadata = TemporalMetadata(
        effective_from=date(2026, 1, 1),
    )

    assert metadata.is_effective_on(
        date(2030, 1, 1)
    )


def test_invalid_effective_period():

    with pytest.raises(ValidationError):

        TemporalMetadata(
            effective_from=date(2027, 1, 1),
            effective_to=date(2026, 1, 1),
        )


def test_missing_effective_start():

    with pytest.raises(ValidationError):

        TemporalMetadata(
            effective_to=date(2027, 1, 1),
        )


@pytest.mark.parametrize(
    "start, end, expected",
    [
        (
            date(2025, 1, 1),
            date(2026, 1, 1),
            False,
        ),
        (
            date(2026, 1, 1),
            date(2027, 1, 1),
            True,
        ),
        (
            date(2026, 6, 1),
            date(2027, 6, 1),
            True,
        ),
        (
            date(2027, 1, 1),
            date(2028, 1, 1),
            False,
        ),
    ],
)
def test_period_overlap(
    policy_chunk,
    start,
    end,
    expected,
):

    assert policy_chunk.overlaps_period(
        start,
        end,
    ) == expected


def test_current_policy_filter(policy_chunk):

    filters = MetadataFilters(
        effective_on=date(2026, 12, 22),
    )

    assert filters.matches(policy_chunk)


def test_future_policy_filter(policy_chunk):

    filters = MetadataFilters(
        effective_on=date(2027, 1, 1),
    )

    assert not filters.matches(policy_chunk)


def test_ordinary_document_without_filters(
    ordinary_chunk,
):

    assert MetadataFilters().matches(
        ordinary_chunk
    )


def test_exclude_non_temporal_document(
    ordinary_chunk,
):

    filters = MetadataFilters(
        effective_on=date(2026, 1, 1),
    )

    assert not filters.matches(ordinary_chunk)


def test_include_non_temporal_document(
    ordinary_chunk,
):

    filters = MetadataFilters(
        effective_on=date(2026, 1, 1),
        include_non_temporal=True,
    )

    assert filters.matches(ordinary_chunk)


def test_combined_filters(policy_chunk):

    filters = MetadataFilters(
        source="leave_policy.pdf",
        file_id="file-1",
        page_number=1,
        document_family="leave_policy",
        effective_on=date(2026, 6, 1),
    )

    assert filters.matches(policy_chunk)


def test_wrong_document_family(policy_chunk):

    filters = MetadataFilters(
        document_family="travel_policy",
    )

    assert not filters.matches(policy_chunk)


def test_incomplete_date_range():

    with pytest.raises(ValidationError):

        MetadataFilters(
            period_start=date(2026, 1, 1),
        )


def test_invalid_date_range():

    with pytest.raises(ValidationError):

        MetadataFilters(
            period_start=date(2027, 1, 1),
            period_end=date(2026, 1, 1),
        )


def test_conflicting_temporal_filters():

    with pytest.raises(ValidationError):

        MetadataFilters(
            effective_on=date(2026, 1, 1),
            period_start=date(2026, 1, 1),
            period_end=date(2027, 1, 1),
        )


def test_sql_parameters():

    target = date(2026, 6, 1)

    filters = MetadataFilters(
        source="policy.pdf",
        document_family="leave_policy",
        effective_on=target,
    )

    conditions, params = filters.to_sql()

    assert "dc.source = %s" in conditions

    assert "d.document_family = %s" in conditions

    assert params == [
        "policy.pdf",
        "leave_policy",
        target,
        target,
    ]

    assert sum(
        condition.count("%s")
        for condition in conditions
    ) == len(params)


def test_empty_sql_filters():

    conditions, params = MetadataFilters().to_sql()

    assert conditions == []
    assert params == []


def test_legacy_filter_compatibility():

    filters = resolve_filters(
        source="policy.pdf",
        page_number=2,
    )

    assert filters.source == "policy.pdf"
    assert filters.page_number == 2


def test_merge_filters():

    filters = resolve_filters(
        MetadataFilters(
            effective_on=date(2026, 1, 1),
        ),
        source="policy.pdf",
    )

    assert filters.source == "policy.pdf"

    assert filters.effective_on == date(
        2026, 1, 1
    )


def test_conflicting_legacy_filters():

    with pytest.raises(ValueError):

        resolve_filters(
            MetadataFilters(
                source="policy-a.pdf",
            ),
            source="policy-b.pdf",
        )


def test_has_filters():

    assert not MetadataFilters().has_filters

    assert MetadataFilters(
        source="policy.pdf",
    ).has_filters

    assert MetadataFilters(
        effective_on=date(2026, 1, 1),
    ).has_filters