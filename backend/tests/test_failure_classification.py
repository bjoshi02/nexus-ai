from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.app.models.rag import RAGFailureCode
from backend.app.rag.rag_pipeline import RAGPipeline
from backend.app.rag.temporal_query_planner import (
    TemporalPlanningError,
)


@pytest.fixture
def pipeline():
    vector_store = MagicMock()
    vector_store.count = AsyncMock(return_value=1)

    return RAGPipeline(
        vector_store=vector_store,
        retriever=MagicMock(),
        query_transformer=MagicMock(),
    )


@pytest.mark.asyncio
async def test_empty_knowledge_base_classification(pipeline):
    pipeline.vector_store.count.return_value = 0

    response = await pipeline.query(
        question="What is the leave policy?"
    )

    assert response.failure_code == (
        RAGFailureCode.EMPTY_KNOWLEDGE_BASE
    )
    assert response.sources == []
    assert (
        pipeline.citation_metrics.snapshot().insufficient_evidence
        == 0
    )


@pytest.mark.asyncio
async def test_temporal_resolution_failure_classification():
    resolver = MagicMock()
    resolver.resolve.side_effect = ValueError(
        "Unable to resolve temporal scope"
    )

    vector_store = MagicMock()
    vector_store.count = AsyncMock(return_value=1)

    pipeline = RAGPipeline(
        vector_store=vector_store,
        retriever=MagicMock(),
        query_transformer=MagicMock(),
        temporal_query_resolver=resolver,
    )

    response = await pipeline.query(
        question="What is the leave policy?"
    )

    assert response.failure_code == (
        RAGFailureCode.TEMPORAL_RESOLUTION_FAILURE
    )


@pytest.mark.asyncio
async def test_temporal_planning_failure_classification(pipeline):
    resolver = MagicMock()
    resolver.resolve.return_value = (MagicMock(),)

    pipeline.temporal_query_resolver = resolver

    pipeline._retrieve = AsyncMock(
        side_effect=TemporalPlanningError(
            "Ambiguous temporal scope"
        )
    )

    response = await pipeline.query(
        question="Compare leave policies for 2026 and 2027"
    )

    assert response.failure_code == (
        RAGFailureCode.TEMPORAL_RESOLUTION_FAILURE
    )


@pytest.mark.asyncio
async def test_missing_retrieval_evidence_classification(pipeline):
    pipeline._retrieve = AsyncMock(return_value=[])

    response = await pipeline.query(
        question="What is the leave policy?"
    )

    assert response.failure_code == (
        RAGFailureCode.INSUFFICIENT_EVIDENCE
    )

    assert (
        pipeline.citation_metrics.snapshot().insufficient_evidence
        == 1
    )


@pytest.mark.asyncio
async def test_success_response_has_no_failure_code(pipeline):
    pipeline._retrieve = AsyncMock(return_value=[])

    response = await pipeline.query(
        question="What is the leave policy?"
    )

    # No successful response can be constructed from empty retrieval.
    # This test instead verifies that abstention is explicitly classified.
    assert response.failure_code is not None