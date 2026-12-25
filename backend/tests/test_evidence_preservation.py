from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.app.core.config import settings
from backend.app.models.document import DocumentChunk
from backend.app.rag.context_optimizer import ContextOptimizer
from backend.app.rag.decomposition_retriever import DecompositionRetriever
from backend.app.rag.evidence_plan import (
    EvidenceBatch, EvidenceGroup, build_evidence_batch, find_cover,
)
from backend.app.rag.metadata_filters import MetadataFilters
from backend.app.rag.rag_pipeline import RAGPipeline
from backend.app.rag.reranker import RerankedResult
from backend.app.rag.token_counter import token_counter


class WordCounter:
    """Deterministic budget for focused unit tests."""
    def count(self, text):
        return len(text.split())


def result(name, content=None, year=None, source="policy.txt"):
    fields = {}
    if year is not None:
        fields = dict(
            document_family="leave_policy", version=str(year),
            effective_from=date(year, 1, 1),
            effective_to=date(year + 1, 1, 1),
        )
    return RerankedResult(
        chunk=DocumentChunk(
            id=name, document_id="doc", file_id="file",
            content=content if content is not None else "content " + name,
            source=source, chunk_index=0, page_number=1,
            **fields,
        ),
        score=0.5, rerank_score=0.9, ranks={}, retrieval_scores={},
    )


def ids(results):
    return [item.chunk_id for item in results]


def budget_for(*items):
    return ContextOptimizer(WordCounter(), 100_000).context_tokens(items)


def test_provenance_and_regular_round_robin():
    a, b, c, d = (result(name) for name in "ABCD")
    batch = build_evidence_batch([[a, b], [c, d]], top_k=3, labels=["q1", "q2"])
    assert isinstance(batch, list)
    assert ids(batch) == ["A", "C", "B"]
    assert ids(batch.candidates) == ["A", "C", "B", "D"]
    assert batch.groups[0].candidate_ids == {"A", "B"}
    assert batch.groups[1].candidate_ids == {"C", "D"}
    assert batch.has_full_coverage()


def test_shared_candidate_preserves_multiple_groups():
    a, b, c = (result(name) for name in "ABC")
    batch = build_evidence_batch([[a, c], [b, c]], top_k=1)
    assert ids(batch) == ["C"]
    assert batch.has_full_coverage()


def test_top_k_two_can_cover_three_groups():
    a, b, c, d = (result(name) for name in "ABCD")
    batch = build_evidence_batch([[a, d], [b, d], [c]], top_k=2)
    assert set(ids(batch)) == {"C", "D"}
    assert batch.has_full_coverage()


def test_impossible_top_k_reports_missing_group():
    a, b = result("A"), result("B")
    batch = build_evidence_batch([[a], [b]], top_k=1)
    assert len(batch) == 1
    assert not batch.has_full_coverage()
    assert batch.missing_groups() == ("target-2",)


def test_empty_group_never_counts_as_covered():
    batch = build_evidence_batch([[result("A")], []], top_k=2)
    assert batch.coverage() == 0.5
    assert batch.missing_groups() == ("target-2",)


def test_exact_cover_handles_shared_candidate_and_budget():
    huge = result("huge", "word " * 90)
    a, b = result("A"), result("B")

    groups = [
        EvidenceGroup("q1", frozenset({"huge", "A"})),
        EvidenceGroup("q2", frozenset({"huge", "B"})),
    ]

    optimizer = ContextOptimizer(
        WordCounter(),
        max_context_tokens=budget_for(a, b),
    )

    anchors = find_cover(
        [huge, a, b],
        groups,
        max_items=2,
        fits=lambda chosen: (
            optimizer.context_tokens(chosen)
            <= optimizer.max_context_tokens
        ),
    )

    assert ids(anchors) == ["A", "B"]


def test_optimizer_reserves_required_groups_before_filler():
    a = result("A", "annual leave 24 days")
    b = result("B", "annual leave 30 days")
    filler = result("filler", "extra information " * 20)
    batch = build_evidence_batch([[a, filler], [b]], top_k=3)
    optimizer = ContextOptimizer(WordCounter(), budget_for(a, b))
    selected = optimizer.optimize(batch)
    assert ids(selected) == ["A", "B"]
    assert batch.has_full_coverage(selected)
    assert optimizer.context_tokens(selected) <= optimizer.max_context_tokens


def test_optimizer_recovers_alternative_outside_initial_top_k():
    large = result("large", "word " * 100)
    short = result("short", "24 days")
    other = result("other", "30 days")
    batch = build_evidence_batch([[large, short], [other]], top_k=2)
    assert ids(batch) == ["large", "other"]
    optimizer = ContextOptimizer(WordCounter(), budget_for(short, other))
    selected = optimizer.optimize(batch)
    assert set(ids(selected)) == {"short", "other"}
    assert batch.has_full_coverage(selected)


def test_optimizer_abstains_when_full_cover_cannot_fit():
    a, b = result("A"), result("B")
    batch = build_evidence_batch([[a], [b]], top_k=2)
    optimizer = ContextOptimizer(WordCounter(), budget_for(a))
    assert optimizer.optimize(batch) == []


def test_optimizer_never_overrides_top_k_to_achieve_coverage():
    a, b = result("A"), result("B")
    batch = build_evidence_batch([[a], [b]], top_k=1)
    optimizer = ContextOptimizer(WordCounter(), 1000)
    assert optimizer.optimize(batch) == []


def test_required_duplicate_text_kept_if_distinct_group_ids():
    a, b = result("A", "same content"), result("B", "same content")
    optimizer = ContextOptimizer(WordCounter(), 1000, dedup_enabled=True)
    batch = build_evidence_batch([[a], [b]], top_k=2)
    assert ids(optimizer.optimize(batch)) == ["A", "B"]
    # Ordinary non-decomposed workflow retains its existing dedup semantics.
    assert ids(optimizer.optimize([a, b])) == ["A"]


def test_anchor_text_is_never_compressed():
    a, b = result("A"), result("B")
    compressor = MagicMock()
    compressor.compress.return_value = "changed"
    optimizer = ContextOptimizer(
        WordCounter(), 1000, compressor=compressor, compression_enabled=True,
    )
    batch = build_evidence_batch([[a], [b]], top_k=2)
    selected = optimizer.optimize(batch, query="compare")
    assert [item.content for item in selected] == [a.content, b.content]
    compressor.compress.assert_not_called()


def test_optional_chunks_may_be_compressed():
    a, b = result("A"), result("B")
    optional = result("optional", "irrelevant " * 20)
    compressor = MagicMock()
    compressor.compress.return_value = "short"
    optimizer = ContextOptimizer(
        WordCounter(), 1000, compressor=compressor, compression_enabled=True,
    )
    batch = build_evidence_batch([[a, optional], [b]], top_k=3)
    selected = optimizer.optimize(batch, query="compare")
    assert ids(selected) == ["A", "B", "optional"]
    assert selected[2].content == "short"
    assert selected[0].content == a.content
    assert selected[1].content == b.content
    assert optional.content != "short"
    compressor.compress.assert_called_once()


def test_unknown_metadata_does_not_prioritize_filename():
    wrong = result("A", source="policy_2027.txt")
    other = result("B", source="policy_2026.txt")
    prioritized = DecompositionRetriever._prioritize_year_matches(
        "policy in 2026", [wrong, other],
    )
    assert ids(prioritized) == ["A", "B"]


def test_effective_range_overlap_beats_filename():
    future = result("future", year=2027, source="policy_2026.txt")
    prior = result("prior", year=2026, source="policy_2027.txt")
    assert ids(DecompositionRetriever._prioritize_year_matches(
        "annual leave 2026", [future, prior],
    )) == ["prior", "future"]


@pytest.mark.asyncio
async def test_decomposition_keeps_partial_group_provenance():
    retriever = MagicMock()
    retriever.search = AsyncMock(side_effect=[[result("A")], []])
    decomposer = MagicMock()
    decomposer.decompose = AsyncMock(return_value=["part one", "part two"])
    batch = await DecompositionRetriever(retriever, decomposer).search("compare parts")
    assert batch.missing_groups() == ("part two",)
    assert retriever.search.await_count == 2


@pytest.mark.asyncio
async def test_fallback_does_not_claim_target_coverage():
    retriever = MagicMock()
    retriever.search = AsyncMock(side_effect=[[], [], [result("fallback")]])
    decomposer = MagicMock()
    decomposer.decompose = AsyncMock(return_value=["part one", "part two"])
    batch = await DecompositionRetriever(retriever, decomposer).search("compare parts")
    assert ids(batch) == ["fallback"]
    assert not batch.has_full_coverage()
    assert len(batch.missing_groups()) == 2


@pytest.fixture
def pipeline():
    store = MagicMock()
    store.count = AsyncMock(return_value=10)
    retriever = MagicMock()
    retriever.search = AsyncMock()
    transformer = MagicMock()
    transformer.rewrite = AsyncMock(return_value="rewritten")
    pipeline = RAGPipeline(store, retriever, transformer)
    pipeline._generate_validated_answer = AsyncMock(return_value="Answer [1]")
    return pipeline


@pytest.mark.asyncio
async def test_temporal_retrieval_carries_target_groups(pipeline):
    a, b = result("A", year=2026), result("B", year=2027)
    pipeline.retriever.search.side_effect = [[a, b], [a, b]]
    targets = (
        MetadataFilters(document_family="leave_policy", period_start=date(2026, 1, 1),
                        period_end=date(2027, 1, 1)),
        MetadataFilters(document_family="leave_policy", period_start=date(2027, 1, 1),
                        period_end=date(2028, 1, 1)),
    )
    batch = await pipeline._retrieve_temporal("compare annual leave", 2, -1, targets)
    assert ids(batch) == ["A", "B"]
    assert batch.groups[0].candidate_ids == {"A"}
    assert batch.groups[1].candidate_ids == {"B"}


@pytest.mark.asyncio
async def test_pipeline_rejects_incomplete_decomposition(pipeline):
    pipeline._retrieve = AsyncMock(return_value=build_evidence_batch(
        [[result("A")], []], top_k=2,
    ))
    response = await pipeline.query("Compare policies")
    assert response.sources == []
    pipeline._generate_validated_answer.assert_not_awaited()


@pytest.mark.asyncio
async def test_pipeline_rechecks_subquery_coverage_after_optimizer(pipeline, monkeypatch):
    a, b = result("A"), result("B")
    pipeline._retrieve = AsyncMock(return_value=build_evidence_batch([[a], [b]], 2))
    pipeline.context_optimizer = MagicMock()
    pipeline.context_optimizer.optimize.return_value = [a]
    monkeypatch.setattr(settings, "RAG_CONTEXT_OPTIMIZATION_ENABLED", True)
    response = await pipeline.query("Compare policies")
    assert response.sources == []
    pipeline._generate_validated_answer.assert_not_awaited()


@pytest.mark.asyncio
async def test_pipeline_uses_coverage_aware_optimizer(pipeline, monkeypatch):
    a, b = result("A"), result("B")
    large = result("large", "word " * 100)
    batch = build_evidence_batch([[large, a], [b]], 2)
    pipeline._retrieve = AsyncMock(return_value=batch)
    pipeline.context_optimizer = ContextOptimizer(WordCounter(), budget_for(a, b))
    monkeypatch.setattr(settings, "RAG_CONTEXT_OPTIMIZATION_ENABLED", True)
    response = await pipeline.query("Compare policies")
    assert {source.chunk_id for source in response.sources} == {"A", "B"}
    pipeline._generate_validated_answer.assert_awaited_once()


def test_real_token_counter_counts_final_formatted_context():
    a = result("A", "Annual leave entitlement is 24 days.", year=2026)
    b = result("B", "Annual leave entitlement is 30 days.", year=2027)
    probe = ContextOptimizer(token_counter, 100_000)
    budget = probe.context_tokens([a, b])
    optimizer = ContextOptimizer(token_counter, budget)
    batch = build_evidence_batch([[a], [b]], 2)
    selected = optimizer.optimize(batch)
    assert batch.has_full_coverage(selected)
    assert optimizer.context_tokens(selected) <= budget
