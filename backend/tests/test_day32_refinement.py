"""Regression tests for mixed temporal queries and rank-aware evidence covers."""
from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.app.models.document import DocumentChunk
from backend.app.rag.evidence_plan import build_evidence_batch, find_ranked_cover
from backend.app.rag.context_optimizer import ContextOptimizer
from backend.app.rag.rag_pipeline import RAGPipeline
from backend.app.rag.reranker import RerankedResult
from backend.app.rag.temporal_query_resolver import TemporalQueryResolver
from backend.app.rag.temporal_query_planner import (
    TemporalPlanningError, plan_temporal_searches,
)


MIXED = (
    "Compare paid annual leave and carry-forward limits in 2026 and 2027, "
    "explain how many WFH days per week are permitted with manager approval, "
    "and whether employees can get reimbursed for passing a professional exam."
)
SCOPED = (
    "What is the sick leave allowance and medical certification threshold in 2027, "
    "and how many weeks of parental leave are available to eligible primary caregivers in 2026?"
)


@pytest.fixture
def resolver():
    return TemporalQueryResolver({
        "leave_policy": ("annual leave", "sick leave", "parental leave", "leave policy"),
    })


def make_result(name, year=None, content=None):
    metadata = {}
    if year is not None:
        metadata = dict(
            document_family="leave_policy", version=str(year),
            effective_from=date(year, 1, 1), effective_to=date(year + 1, 1, 1),
        )
    return RerankedResult(
        chunk=DocumentChunk(
            id=name, document_id="doc", file_id="file",
            source="policy.txt", chunk_index=0, page_number=1,
            content=content or f"Evidence {name}", **metadata,
        ),
        score=0.5, rerank_score=0.9, ranks={}, retrieval_scores={},
    )


def ids(results):
    return [result.chunk_id for result in results]


def make_cover():
    a, b, shared = (make_result(name) for name in ("A", "B", "shared"))
    return build_evidence_batch([[a, shared], [b, shared]], top_k=2)


def test_mixed_temporal_question_creates_four_independent_units(resolver):
    units = plan_temporal_searches(MIXED, resolver.resolve(MIXED), resolver)
    assert len(units) == 4
    assert {unit.filters.period_start.year for unit in units[:2]} == {2026, 2027}
    assert units[0].query == units[1].query
    assert "WFH" not in units[0].query
    assert "WFH" in units[2].query and units[2].filters is None
    assert "professional exam" in units[3].query and units[3].filters is None


def test_each_temporal_clause_uses_its_own_year(resolver):
    units = plan_temporal_searches(SCOPED, resolver.resolve(SCOPED), resolver)
    assert len(units) == 2
    assert units[0].filters.period_start == date(2027, 1, 1)
    assert units[1].filters.period_start == date(2026, 1, 1)
    assert "sick leave" in units[0].query and "parental leave" not in units[0].query
    assert "parental leave" in units[1].query and "sick leave" not in units[1].query


def test_simple_comparison_retains_both_years(resolver):
    query = "Compare annual leave in 2026 and 2027"
    units = plan_temporal_searches(query, resolver.resolve(query), resolver)
    assert len(units) == 2
    assert all(unit.query == query for unit in units)
    assert {unit.filters.period_start.year for unit in units} == {2026, 2027}


def test_unscoped_followup_does_not_search_as_ordinary_question(resolver):
    query = "Annual leave in 2026 and what about 2027?"
    with pytest.raises(TemporalPlanningError):
        plan_temporal_searches(
            query, resolver.resolve("Compare annual leave in 2026 and 2027"), resolver,
        )


def test_mixed_query_unit_limit_fails_closed(resolver):
    with pytest.raises(TemporalPlanningError, match="Too many"):
        plan_temporal_searches(MIXED, resolver.resolve(MIXED), resolver, max_units=3)


def test_groups_preserve_original_rank_order():
    batch = make_cover()
    assert batch.groups[0].ranked_candidate_ids == ("A", "shared")
    assert batch.groups[1].ranked_candidate_ids == ("B", "shared")


def test_ranked_cover_prefers_first_ranked_evidence_for_both_groups():
    batch = make_cover()
    selected = find_ranked_cover(batch.candidates, batch.groups, max_items=2)
    assert ids(selected) == ["A", "B"]


def test_ranked_cover_uses_shared_candidate_when_top_k_is_one():
    batch = make_cover()
    selected = find_ranked_cover(batch.candidates, batch.groups, max_items=1)
    assert ids(selected) == ["shared"]


def test_ranked_cover_uses_shared_candidate_when_budget_requires_it():
    batch = make_cover()
    selected = find_ranked_cover(
        batch.candidates, batch.groups, max_items=2,
        fits=lambda items: len(items) == 1,
    )
    assert ids(selected) == ["shared"]


def test_ranked_cover_chooses_next_feasible_ranked_set():
    batch = make_cover()
    selected = find_ranked_cover(
        batch.candidates, batch.groups, max_items=2,
        fits=lambda items: "A" not in ids(items),
    )
    assert ids(selected) == ["B", "shared"]
    assert batch.has_full_coverage(selected)


def test_ranked_cover_returns_none_if_no_set_fits():
    batch = make_cover()
    assert find_ranked_cover(
        batch.candidates, batch.groups, max_items=2, fits=lambda _: False,
    ) is None


def test_large_combinatorial_space_falls_back_to_feasible_cover():
    batch = make_cover()
    selected = find_ranked_cover(
        batch.candidates, batch.groups, max_items=2, max_combinations=1,
    )
    assert batch.has_full_coverage(selected)


def test_ranked_optimizer_protects_full_text_of_high_ranked_anchors():
    batch = make_cover()
    compressor = MagicMock()
    compressor.compress.return_value = "compressed"
    counter = SimpleNamespace(count=lambda text: len(text.split()))
    optimizer = ContextOptimizer(
        counter, 1000, compressor=compressor, compression_enabled=True,
    )
    selected = optimizer.optimize(batch, query="compare")
    assert ids(selected) == ["A", "B"]
    assert [item.content for item in selected] == [
        batch.candidates[0].content, batch.candidates[1].content,
    ]
    compressor.compress.assert_not_called()


@pytest.fixture
def pipeline(resolver):
    store = MagicMock()
    store.count = AsyncMock(return_value=10)
    retriever = MagicMock()
    retriever.search = AsyncMock()
    transformer = MagicMock()
    transformer.rewrite = AsyncMock(return_value="rewritten")
    pipeline = RAGPipeline(
        store, retriever, transformer, temporal_query_resolver=resolver,
    )
    pipeline._generate_validated_answer = AsyncMock(return_value="Answer [1]")
    return pipeline


@pytest.mark.asyncio
async def test_mixed_pipeline_routes_ordinary_questions_without_temporal_filters(pipeline):
    # Return both years from temporal searches so exact eligibility is tested,
    # independent of the original resolver's ordering of temporal targets.
    a, b, c, d = (
        make_result("2026", year=2026), make_result("2027", year=2027),
        make_result("WFH"), make_result("exam"),
    )
    pipeline.retriever.search.side_effect = [[a, b], [a, b], [c], [d]]
    targets = pipeline.temporal_query_resolver.resolve(MIXED)
    batch = await pipeline._retrieve_temporal(MIXED, 5, -1, targets)
    assert len(batch.groups) == 4
    assert set(ids(batch)) == {"2026", "2027", "WFH", "exam"}
    assert batch.has_full_coverage()
    calls = [call.kwargs for call in pipeline.retriever.search.await_args_list]
    assert len(calls) == 4
    assert all("filters" in call for call in calls[:2])
    assert all("filters" not in call for call in calls[2:])
    assert "WFH" in calls[2]["query"]
    assert "professional exam" in calls[3]["query"]


@pytest.mark.asyncio
async def test_mixed_pipeline_abstains_if_ordinary_group_is_missing(pipeline):
    a, b, c = (
        make_result("2026", year=2026), make_result("2027", year=2027),
        make_result("WFH"),
    )
    pipeline.retriever.search.side_effect = [[a, b], [a, b], [c], []]
    response = await pipeline.query(MIXED, top_k=5)
    assert response.answer == pipeline.INSUFFICIENT_CONTEXT_ANSWER
    assert response.sources == []
    pipeline._generate_validated_answer.assert_not_awaited()


@pytest.mark.asyncio
async def test_ambiguous_temporal_query_does_not_trigger_unfiltered_retrieval(
    pipeline,
):
    from backend.app.rag.temporal_query_planner import (
        TemporalPlanningError,
    )

    targets = pipeline.temporal_query_resolver.resolve(
        "Compare annual leave in 2026 and 2027"
    )

    with pytest.raises(TemporalPlanningError):
        await pipeline._retrieve_temporal(
            "Annual leave in 2026 and what about 2027?",
            5,
            -1,
            targets,
        )

    pipeline.retriever.search.assert_not_awaited()
