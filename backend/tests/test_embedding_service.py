from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.app.services.embedding_service import EmbeddingService


@pytest.mark.asyncio
async def test_ollama_document_embeddings_use_document_prefix(
    monkeypatch,
):
    service = EmbeddingService.__new__(EmbeddingService)
    service.provider = "ollama"
    service.model = "nomic-embed-text"
    service.batch_size = 32

    generate = AsyncMock(return_value=[[0.1] * 768])
    monkeypatch.setattr(
        service,
        "_generate_embeddings",
        generate,
    )

    result = await service.embed_documents(["policy text"])

    assert result == [[0.1] * 768]
    assert generate.call_args.args[0] == [
        "search_document: policy text"
    ]


@pytest.mark.asyncio
async def test_ollama_query_embedding_uses_query_prefix(
    monkeypatch,
):
    service = EmbeddingService.__new__(EmbeddingService)
    service.provider = "ollama"

    generate = AsyncMock(return_value=[[0.2] * 768])
    monkeypatch.setattr(
        service,
        "_generate_embeddings",
        generate,
    )

    result = await service.embed_query("annual leave")

    assert result == [0.2] * 768
    assert generate.call_args.args[0] == [
        "search_query: annual leave"
    ]


@pytest.mark.asyncio
async def test_openai_document_embeddings_do_not_use_nomic_prefix(
    monkeypatch,
):
    service = EmbeddingService.__new__(EmbeddingService)
    service.provider = "openai"
    service.batch_size = 32

    generate = AsyncMock(return_value=[[0.3] * 768])
    monkeypatch.setattr(
        service,
        "_generate_embeddings",
        generate,
    )

    await service.embed_documents(["policy text"])

    assert generate.call_args.args[0] == ["policy text"]


@pytest.mark.asyncio
async def test_openai_query_embeddings_do_not_use_nomic_prefix(
    monkeypatch,
):
    service = EmbeddingService.__new__(EmbeddingService)
    service.provider = "openai"

    generate = AsyncMock(return_value=[[0.4] * 768])
    monkeypatch.setattr(
        service,
        "_generate_embeddings",
        generate,
    )

    await service.embed_query("annual leave")

    assert generate.call_args.args[0] == ["annual leave"]


@pytest.mark.asyncio
async def test_empty_embedding_input_returns_empty_list():
    service = EmbeddingService.__new__(EmbeddingService)

    assert await service._generate_embeddings([]) == []


@pytest.mark.asyncio
async def test_embedding_dimension_mismatch_is_rejected(
    monkeypatch,
):
    service = EmbeddingService.__new__(EmbeddingService)
    service.provider = "ollama"
    service.model = "nomic-embed-text"

    response = SimpleNamespace(
            raise_for_status=lambda: None,
        json=lambda: {"embeddings": [[0.1] * 10]},
    )

    class MockHTTPClient:
        async def post(self, *args, **kwargs):
            return response

    service.client = MockHTTPClient()

    with pytest.raises(
        ValueError,
        match="Embedding dimension mismatch",
    ):
        await service._generate_embeddings(["test"])


@pytest.mark.asyncio
async def test_openai_embeddings_request_configured_dimensions(
    monkeypatch,
):
    from backend.app.core.config import settings

    service = EmbeddingService.__new__(EmbeddingService)
    service.provider = "openai"
    service.model = "text-embedding-3-small"

    create = AsyncMock(
        return_value=SimpleNamespace(
            data=[
                SimpleNamespace(embedding=[0.1] * 768),
            ]
        )
    )

    service.client = SimpleNamespace(
        embeddings=SimpleNamespace(create=create)
    )

    result = await service._generate_embeddings(["test"])

    assert len(result) == 1
    assert len(result[0]) == 768

    request = create.call_args.kwargs
    assert request["model"] == "text-embedding-3-small"
    assert request["input"] == ["test"]
    assert request["dimensions"] == settings.EMBEDDING_DIMENSION
