from unittest.mock import AsyncMock

import pytest

from backend.app.rag.query_router import (
    QueryRouter,
    RetrievalStrategy,
)

from backend.app.rag.routing_retriever import (
    RoutingRetriever,
)

from dataclasses import dataclass
from unittest.mock import Mock

from backend.app.rag.hybrid_retriever import (
    RetrievalResult,
)

@dataclass
class MockRetrievalResult:

    chunk: Mock
    score: float = 0.9

    @property
    def chunk_id(self) -> str:
        return str(self.chunk.id)

    @property
    def content(self) -> str:
        return self.chunk.content


def create_result(
    chunk_id: str,
) -> RetrievalResult:

    chunk = Mock()

    chunk.id = chunk_id
    chunk.content = "Sample document content"

    return MockRetrievalResult(
        chunk=chunk,
        score=0.9,
    )


@pytest.fixture
def retrievers():
    return {
        RetrievalStrategy.SPARSE: AsyncMock(),
        RetrievalStrategy.RERANKED: AsyncMock(),
        RetrievalStrategy.MULTI_QUERY: AsyncMock(),
    }


@pytest.fixture
def routing_retriever(retrievers):
    return RoutingRetriever(
        router=QueryRouter(),
        retrievers=retrievers,
    )

@pytest.mark.asyncio
async def test_sparse_routing(
    routing_retriever,
    retrievers,
):
    sparse = retrievers[RetrievalStrategy.SPARSE]

    sparse.search.return_value = [
        create_result("chunk-1")
    ]

    results = await routing_retriever.search(
        query="What is policy HR-102?"
    )

    assert len(results) == 1
    assert results[0].chunk_id == "chunk-1"
    assert results[0].score == 0.9
    assert results[0].content == "Sample document content"

    sparse.search.assert_awaited_once_with(
        query="What is policy HR-102?",
        top_k=5,
        source=None,
        file_id=None,
        page_number=None,
    )

    retrievers[
        RetrievalStrategy.RERANKED
    ].search.assert_not_awaited()


@pytest.mark.asyncio
async def test_default_routing(
    routing_retriever,
    retrievers,
):
    reranked = retrievers[
        RetrievalStrategy.RERANKED
    ]

    reranked.search.return_value = ["chunk-2"]

    results = await routing_retriever.search(
        query="What is the WFH policy?",
        top_k=5,
    )

    assert results == ["chunk-2"]

    reranked.search.assert_awaited_once_with(
        query="What is the WFH policy?",
        top_k=5,
        source=None,
        file_id=None,
        page_number=None,
        threshold=-1.0,
    )


@pytest.mark.asyncio
async def test_multi_query_routing(
    routing_retriever,
    retrievers,
):
    multi_query = retrievers[
        RetrievalStrategy.MULTI_QUERY
    ]

    multi_query.search.return_value = ["chunk-3"]

    results = await routing_retriever.search(
        query="Compare annual leave and sick leave"
    )

    assert results == ["chunk-3"]

    multi_query.search.assert_awaited_once()


@pytest.mark.asyncio
async def test_preserves_metadata_filters(
    routing_retriever,
    retrievers,
):
    reranked = retrievers[
        RetrievalStrategy.RERANKED
    ]

    reranked.search.return_value = ["chunk-4"]

    await routing_retriever.search(
        query="What is the leave policy?",
        top_k=4,
        source="employee_policy_2027.txt",
        file_id="file-123",
        page_number=2,
        threshold=0.3,
    )

    reranked.search.assert_awaited_once_with(
        query="What is the leave policy?",
        top_k=4,
        source="employee_policy_2027.txt",
        file_id="file-123",
        page_number=2,
        threshold=0.3,
    )


@pytest.mark.asyncio
async def test_empty_result_fallback(
    routing_retriever,
    retrievers,
):
    sparse = retrievers[
        RetrievalStrategy.SPARSE
    ]

    reranked = retrievers[
        RetrievalStrategy.RERANKED
    ]

    sparse.search.return_value = []
    reranked.search.return_value = ["fallback-chunk"]

    results = await routing_retriever.search(
        query="What is policy HR-102?",
        source="employee_policy.txt",
        threshold=0.3,
    )

    assert results == ["fallback-chunk"]

    sparse.search.assert_awaited_once()

    reranked.search.assert_awaited_once_with(
        query="What is policy HR-102?",
        top_k=5,
        source="employee_policy.txt",
        file_id=None,
        page_number=None,
        threshold=0.3,
    )


@pytest.mark.asyncio
async def test_unconfigured_strategy_fallback(
    retrievers,
):
    retrievers.pop(
        RetrievalStrategy.MULTI_QUERY
    )

    routing_retriever = RoutingRetriever(
        router=QueryRouter(),
        retrievers=retrievers,
    )

    reranked = retrievers[
        RetrievalStrategy.RERANKED
    ]

    reranked.search.return_value = ["fallback-chunk"]

    results = await routing_retriever.search(
        query="Compare annual leave and sick leave"
    )

    assert results == ["fallback-chunk"]

    reranked.search.assert_awaited_once()


@pytest.mark.asyncio
async def test_empty_query(
    routing_retriever,
    retrievers,
):
    results = await routing_retriever.search(
        query=" "
    )

    assert results == []

    for retriever in retrievers.values():
        retriever.search.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params",
    [
        {"top_k": 0},
        {"top_k": -1},
        {"threshold": 1.5},
        {"threshold": -1.5},
    ],
)
async def test_invalid_parameters(
    routing_retriever,
    params,
):
    with pytest.raises(ValueError):
        await routing_retriever.search(
            query="What is the WFH policy?",
            **params,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query, strategy",
    [
        (
            "What is policy HR-102?",
            RetrievalStrategy.SPARSE,
        ),
        (
            "What is the WFH policy?",
            RetrievalStrategy.RERANKED,
        ),
        (
            "Compare annual leave and sick leave",
            RetrievalStrategy.MULTI_QUERY,
        ),
    ],
)


async def test_common_result_contract(
    routing_retriever,
    retrievers,
    query,
    strategy,
):

    retrievers[strategy].search.return_value = [
        create_result("chunk-1")
    ]

    results = await routing_retriever.search(
        query=query
    )

    result = results[0]

    assert result.chunk_id == "chunk-1"
    assert result.chunk.id == "chunk-1"
    assert result.content == result.chunk.content
    assert isinstance(result.score, float)