from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.app.rag.multi_query_retriever import (
    MultiQueryRetriever,
)


def make_result(
    chunk_id: str,
    score: float = 0.5,
):
    chunk = SimpleNamespace(
        id=chunk_id,
        content=f"Content of {chunk_id}",
    )

    return SimpleNamespace(
        chunk=chunk,
        chunk_id=chunk_id,
        content=chunk.content,
        score=score,
        retrieval_scores={
            "dense": score,
            "lexical": 0.4,
        },
    )


@pytest.fixture
def components(monkeypatch):

    monkeypatch.setattr(
        "backend.app.rag.multi_query_retriever."
        "settings.RAG_QUERY_REWRITE_ENABLED",
        False,
    )

    retriever = AsyncMock()

    query_expander = AsyncMock()

    query_expander.expand.return_value = [
        "original query",
        "alternative query",
    ]

    multi_query_retriever = MultiQueryRetriever(
        retriever=retriever,
        query_expander=query_expander,
        num_queries=3,
        candidate_k=20,
        rrf_k=60,
    )

    return (
        multi_query_retriever,
        retriever,
        query_expander,
    )


@pytest.mark.asyncio
async def test_query_deduplication(components):

    multi, _, expander = components

    expander.expand.return_value = [
        "original query",
        "ORIGINAL QUERY",
        "",
        "alternative query",
        "Alternative Query",
        "third query",
    ]

    queries = await multi._build_queries(
        "original query"
    )

    assert queries == [
        "original query",
        "alternative query",
        "third query",
    ]


@pytest.mark.asyncio
async def test_cross_query_fusion(components):

    multi, retriever, _ = components

    retriever.search.side_effect = [
        [
            make_result("A"),
            make_result("B"),
        ],
        [
            make_result("B"),
            make_result("C"),
        ],
    ]

    results = await multi.search(
        query="original query",
        top_k=3,
    )

    assert len(results) == 3

    assert results[0].chunk_id == "B"

    assert results[0].score == pytest.approx(
        1 / 62 + 1 / 61
    )

    assert results[0].ranks == {
        "query_0": 2,
        "query_1": 1,
    }

    assert len({
        result.chunk_id
        for result in results
    }) == 3


@pytest.mark.asyncio
async def test_metadata_filters(components):

    multi, retriever, _ = components

    retriever.search.return_value = []

    await multi.search(
        query="original query",
        top_k=5,
        source="policy.txt",
        file_id="file-123",
        page_number=2,
        threshold=0.5,
    )

    assert retriever.search.await_count == 2

    for call in retriever.search.await_args_list:

        assert call.kwargs["source"] == "policy.txt"

        assert call.kwargs["file_id"] == "file-123"

        assert call.kwargs["page_number"] == 2

        assert call.kwargs["threshold"] == 0.5

        assert call.kwargs["top_k"] == 20


@pytest.mark.asyncio
async def test_score_preservation(components):

    multi, retriever, _ = components

    retriever.search.side_effect = [
        [make_result("A", 0.7)],
        [make_result("A", 0.9)],
    ]

    results = await multi.search(
        query="original query",
        top_k=5,
    )

    assert len(results) == 1

    result = results[0]

    assert result.retrieval_scores["dense"] == 0.9

    assert result.retrieval_scores["lexical"] == 0.4

    assert result.query_scores == {
        "query_0": 0.7,
        "query_1": 0.9,
    }

    assert len(result.query_results) == 2


@pytest.mark.asyncio
async def test_empty_query(components):

    multi, retriever, expander = components

    results = await multi.search("   ")

    assert results == []

    retriever.search.assert_not_awaited()

    expander.expand.assert_not_awaited()


@pytest.mark.asyncio
async def test_invalid_top_k(components):

    multi, _, _ = components

    with pytest.raises(ValueError):

        await multi.search(
            query="original query",
            top_k=0,
        )


@pytest.mark.asyncio
async def test_invalid_threshold(components):

    multi, _, _ = components

    with pytest.raises(ValueError):

        await multi.search(
            query="original query",
            threshold=1.5,
        )


@pytest.mark.asyncio
async def test_rewriting_enabled(
    components,
    monkeypatch,
):

    multi, _, expander = components

    monkeypatch.setattr(
        "backend.app.rag.multi_query_retriever."
        "settings.RAG_QUERY_REWRITE_ENABLED",
        True,
    )

    expander.rewrite.return_value = (
        "rewritten query"
    )

    expander.expand.return_value = [
        "rewritten query",
        "alternative query",
    ]

    queries = await multi._build_queries(
        "original query"
    )

    assert queries == [
        "original query",
        "rewritten query",
        "alternative query",
    ]

    expander.rewrite.assert_awaited_once_with(
        "original query"
    )

    expander.expand.assert_awaited_once_with(
        "rewritten query"
    )