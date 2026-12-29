from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.app.core.config import settings
from backend.app.rag.rag_pipeline import RAGPipeline
from backend.app.services.llm_service import llm_service


@pytest.fixture
def pipeline():
    instance = RAGPipeline(
        vector_store=MagicMock(),
        retriever=MagicMock(),
        query_transformer=MagicMock(),
    )

    return instance


@pytest.fixture
def sources():
    return [
        SimpleNamespace(reference_id=1),
        SimpleNamespace(reference_id=2),
    ]


@pytest.mark.asyncio
async def test_valid_answer_requires_no_retry(
    pipeline,
    sources,
    monkeypatch,
):
    monkeypatch.setattr(
        settings, "RAG_CITATION_VALIDATION_ENABLED", True
    )
    monkeypatch.setattr(
        settings, "RAG_CITATION_RETRY_ENABLED", True
    )

    generator = AsyncMock(
        return_value="Employees receive 24 leaves [1]."
    )

    monkeypatch.setattr(
        llm_service, "generate_response", generator
    )

    answer = await pipeline._generate_validated_answer(
        "Test prompt",
        sources,
    )

    assert answer == "Employees receive 24 leaves [1]."
    generator.assert_awaited_once()

    metrics = pipeline.citation_metrics.snapshot()

    assert metrics.validation_attempts == 1
    assert metrics.validation_failures == 0
    assert metrics.retry_attempts == 0
    assert metrics.successful_recoveries == 0
    assert metrics.final_failures == 0


@pytest.mark.asyncio
async def test_invalid_citation_recovers_after_retry(
    pipeline,
    sources,
    monkeypatch,
):
    monkeypatch.setattr(
        settings, "RAG_CITATION_VALIDATION_ENABLED", True
    )
    monkeypatch.setattr(
        settings, "RAG_CITATION_RETRY_ENABLED", True
    )

    generator = AsyncMock(
        side_effect=[
            "Employees receive 24 leaves [99].",
            "Employees receive 24 leaves [1].",
        ]
    )

    monkeypatch.setattr(
        llm_service, "generate_response", generator
    )

    answer = await pipeline._generate_validated_answer(
        "Test prompt",
        sources,
    )

    assert answer == "Employees receive 24 leaves [1]."
    assert generator.await_count == 2

    metrics = pipeline.citation_metrics.snapshot()

    assert metrics.validation_attempts == 2
    assert metrics.validation_failures == 1
    assert metrics.retry_attempts == 1
    assert metrics.successful_recoveries == 1
    assert metrics.final_failures == 0


@pytest.mark.asyncio
async def test_invalid_citation_fails_after_retry(
    pipeline,
    sources,
    monkeypatch,
):
    monkeypatch.setattr(
        settings, "RAG_CITATION_VALIDATION_ENABLED", True
    )
    monkeypatch.setattr(
        settings, "RAG_CITATION_RETRY_ENABLED", True
    )

    generator = AsyncMock(
        side_effect=[
            "Answer [99].",
            "Still invalid [100].",
        ]
    )

    monkeypatch.setattr(
        llm_service, "generate_response", generator
    )

    answer = await pipeline._generate_validated_answer(
        "Test prompt",
        sources,
    )

    assert answer == pipeline.INSUFFICIENT_CONTEXT_ANSWER

    metrics = pipeline.citation_metrics.snapshot()

    assert metrics.validation_attempts == 2
    assert metrics.validation_failures == 2
    assert metrics.retry_attempts == 1
    assert metrics.successful_recoveries == 0
    assert metrics.final_failures == 1


@pytest.mark.asyncio
async def test_invalid_citation_without_retry(
    pipeline,
    sources,
    monkeypatch,
):
    monkeypatch.setattr(
        settings, "RAG_CITATION_VALIDATION_ENABLED", True
    )
    monkeypatch.setattr(
        settings, "RAG_CITATION_RETRY_ENABLED", False
    )

    generator = AsyncMock(return_value="Answer [99].")

    monkeypatch.setattr(
        llm_service, "generate_response", generator
    )

    answer = await pipeline._generate_validated_answer(
        "Test prompt",
        sources,
    )

    assert answer == pipeline.INSUFFICIENT_CONTEXT_ANSWER
    generator.assert_awaited_once()

    metrics = pipeline.citation_metrics.snapshot()

    assert metrics.validation_attempts == 1
    assert metrics.validation_failures == 1
    assert metrics.retry_attempts == 0
    assert metrics.final_failures == 1


@pytest.mark.asyncio
async def test_validation_disabled_skips_validation(
    pipeline,
    sources,
    monkeypatch,
):
    monkeypatch.setattr(
        settings, "RAG_CITATION_VALIDATION_ENABLED", False
    )

    generator = AsyncMock(return_value="Answer without citations.")

    monkeypatch.setattr(
        llm_service, "generate_response", generator
    )

    answer = await pipeline._generate_validated_answer(
        "Test prompt",
        sources,
    )

    assert answer == "Answer without citations."

    metrics = pipeline.citation_metrics.snapshot()

    assert metrics.validation_attempts == 0
    assert metrics.retry_attempts == 0


@pytest.mark.asyncio
async def test_empty_llm_response_raises_error(
    pipeline,
    sources,
    monkeypatch,
):
    generator = AsyncMock(return_value="")

    monkeypatch.setattr(
        llm_service, "generate_response", generator
    )

    with pytest.raises(
        RuntimeError,
        match="LLM returned an empty response",
    ):
        await pipeline._generate_validated_answer(
            "Test prompt",
            sources,
        )

    assert pipeline.citation_metrics.snapshot().validation_attempts == 0


def test_insufficient_evidence_is_tracked_separately(
    pipeline,
):
    pipeline._empty_response("Test question")

    metrics = pipeline.citation_metrics.snapshot()

    assert metrics.insufficient_evidence == 1
    assert metrics.validation_attempts == 0
    assert metrics.validation_failures == 0
    assert metrics.final_failures == 0

@pytest.mark.asyncio
async def test_invalid_citation_returns_failure_code(
    pipeline,
    sources,
    monkeypatch,
):
    from backend.app.models.rag import RAGFailureCode

    monkeypatch.setattr(
        settings, "RAG_CITATION_VALIDATION_ENABLED", True
    )
    monkeypatch.setattr(
        settings, "RAG_CITATION_RETRY_ENABLED", False
    )

    monkeypatch.setattr(
        llm_service,
        "generate_response",
        AsyncMock(return_value="Answer [99]."),
    )

    answer, failure_code = (
        await pipeline._generate_validated_answer(
            "Test prompt",
            sources,
            return_failure_code=True,
        )
    )

    assert answer == pipeline.INSUFFICIENT_CONTEXT_ANSWER
    assert failure_code == RAGFailureCode.INVALID_CITATIONS