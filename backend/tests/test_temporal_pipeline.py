from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.app.core.config import settings
from backend.app.models.document import DocumentChunk, DocumentMetadata
from backend.app.rag.context_format import format_context_block
from backend.app.rag.rag_pipeline import RAGPipeline
from backend.app.rag.temporal_query_resolver import TemporalQueryResolver


def make_result(year, index=0):
    chunk = DocumentChunk(
        id=f"{year}-{index}",
        document_id=str(year),
        file_id=str(year),
        content=f"Annual leave in {year}",
        source=f"policy-{year}.txt",
        chunk_index=index,
        document_family="leave_policy",
        version=str(year),
        effective_from=date(year, 1, 1),
        effective_to=date(year + 1, 1, 1),
    )
    return SimpleNamespace(
        chunk=chunk,
        chunk_id=chunk.id,
        content=chunk.content,
        score=0.5,
        rerank_score=0.8,
        retrieval_scores={"dense": 0.8},
        ranks={"dense": 1},
    )


@pytest.fixture
def pipeline():
    store = MagicMock()
    store.count = AsyncMock(return_value=6)
    retriever = MagicMock()
    retriever.search = AsyncMock(return_value=[])
    transformer = MagicMock()
    transformer.rewrite = AsyncMock(return_value="rewritten question")
    pipeline = RAGPipeline(
        vector_store=store,
        retriever=retriever,
        query_transformer=transformer,
        temporal_query_resolver=TemporalQueryResolver(
            {"leave_policy": ("annual leave", "sick leave")}
        ),
    )
    pipeline._generate_validated_answer = AsyncMock(
        return_value="Grounded answer [1]."
    )
    return pipeline


@pytest.mark.asyncio
async def test_explicit_year_uses_original_query_and_filter(pipeline):
    result = make_result(2026)
    pipeline.retriever.search.return_value = [result]
    question = "Annual leave in 2026"
    response = await pipeline.query(question)
    call = pipeline.retriever.search.await_args.kwargs
    assert call["query"] == question
    assert call["filters"].period_start == date(2026, 1, 1)
    pipeline.query_transformer.rewrite.assert_not_awaited()
    assert response.sources[0].version == "2026"
    assert response.sources[0].effective_from == date(2026, 1, 1)
    assert "Effective from: 2026-01-01" in (
        pipeline._generate_validated_answer.await_args.kwargs["prompt"]
    )


@pytest.mark.asyncio
async def test_current_query_resolves_to_today(pipeline):
    today = date.today()
    pipeline.retriever.search.return_value = [make_result(today.year)]
    await pipeline.query("What is my annual leave?")
    filters = pipeline.retriever.search.await_args.kwargs["filters"]
    assert filters.effective_on == today


@pytest.mark.asyncio
async def test_comparison_round_robin(pipeline):
    pipeline.retriever.search.side_effect = [
        [make_result(2026, 0), make_result(2026, 1)],
        [make_result(2027, 0), make_result(2027, 1)],
    ]
    response = await pipeline.query(
        "Compare annual leave in 2026 and 2027", top_k=2,
    )
    assert [reference.version for reference in response.sources] == ["2026", "2027"]
    assert pipeline.retriever.search.await_count == 2


@pytest.mark.asyncio
async def test_missing_period_abstains_without_unfiltered_fallback(pipeline):
    pipeline.retriever.search.side_effect = [[make_result(2026)], []]
    response = await pipeline.query("Compare annual leave in 2026 and 2027")
    assert response.answer == pipeline.INSUFFICIENT_CONTEXT_ANSWER
    assert response.sources == []
    assert pipeline.retriever.search.await_count == 2
    pipeline._generate_validated_answer.assert_not_awaited()


@pytest.mark.asyncio
async def test_wrong_version_is_rejected(pipeline):
    pipeline.retriever.search.return_value = [make_result(2027)]
    response = await pipeline.query("Annual leave in 2026")
    assert response.sources == []
    pipeline._generate_validated_answer.assert_not_awaited()


@pytest.mark.asyncio
async def test_context_optimization_missing_period_abstains(pipeline, monkeypatch):
    monkeypatch.setattr(settings, "RAG_CONTEXT_OPTIMIZATION_ENABLED", True)
    pipeline.retriever.search.side_effect = [
        [make_result(2026)], [make_result(2027)],
    ]
    pipeline.context_optimizer = MagicMock()
    pipeline.context_optimizer.optimize.return_value = [make_result(2026)]
    response = await pipeline.query("Compare annual leave in 2026 and 2027")
    assert response.answer == pipeline.INSUFFICIENT_CONTEXT_ANSWER
    pipeline._generate_validated_answer.assert_not_awaited()


@pytest.mark.asyncio
async def test_ordinary_query_keeps_existing_path(pipeline):
    await pipeline.query("Explain Java inheritance")
    assert "filters" not in pipeline.retriever.search.await_args.kwargs


@pytest.mark.asyncio
async def test_unsupported_range_abstains_without_search(pipeline):
    response = await pipeline.query("Annual leave from 2025 to 2027")
    assert response.answer == pipeline.INSUFFICIENT_CONTEXT_ANSWER
    pipeline.retriever.search.assert_not_awaited()


def test_legacy_context_format_unchanged():
    text = format_context_block(1, "file.txt", 2, "hello")
    assert text == "[1]\nSource: file.txt\nPage: 2\nContent:\nhello"


def test_duplicate_metadata_conflict(pipeline):
    existing = DocumentMetadata(
        filename="policy.txt", content_hash="a" * 64,
        file_type=".txt", file_size=1, chunk_count=1,
        document_family="leave_policy", version="2026",
        effective_from=date(2026, 1, 1),
    )
    with pytest.raises(ValueError, match="different temporal metadata"):
        pipeline._check_duplicate_metadata(existing, {"version": "2027"})
