from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from backend.app.core.config import Settings, settings
from backend.app.services import embedding_service as embedding_module
from backend.app.services import llm_service as llm_module


def test_gemini_llm_requires_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            GEMINI_API_KEY=None,
            LLM_PROVIDER="gemini",
        )


def test_gemini_embedding_requires_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            GEMINI_API_KEY=None,
            EMBEDDING_PROVIDER="gemini",
        )


def test_gemini_configuration_defaults():
    config = Settings(
        _env_file=None,
        LLM_PROVIDER="gemini",
        EMBEDDING_PROVIDER="gemini",
        GEMINI_API_KEY="test-key",
    )

    assert config.GEMINI_MODEL == "gemini-3.8-flash"
    assert config.AGENT_GEMINI_MODEL == config.GEMINI_MODEL
    assert config.EMBEDDING_MODEL == "gemini-embedding-001"
    assert config.EMBEDDING_DIMENSION == 768


def test_gemini_configuration_accepts_agent_model():
    config = Settings(
        _env_file=None,
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY="test-key",
        GEMINI_MODEL="gemini-3.8-flash",
        AGENT_GEMINI_MODEL="gemini-agent-test",
    )

    assert config.AGENT_GEMINI_MODEL == "gemini-agent-test"


def test_gemini_api_key_is_hidden_from_repr():
    config = Settings(
        _env_file=None,
        GEMINI_API_KEY="sensitive-test-key",
    )

    assert "sensitive-test-key" not in repr(config)


def test_gemini_llm_initialization(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(settings, "GEMINI_MODEL", "gemini-3.8-flash")

    client_constructor = Mock()
    monkeypatch.setattr(
        llm_module,
        "AsyncOpenAI",
        client_constructor,
    )

    service = llm_module.LLMService()

    assert service.provider == "gemini"
    assert service.model == "gemini-3.8-flash"

    client_constructor.assert_called_once_with(
        api_key="test-key",
        base_url=llm_module.GEMINI_OPENAI_BASE_URL,
        timeout=settings.LLM_TIMEOUT,
        max_retries=0,
    )


def test_gemini_agent_model_selection(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(settings, "GEMINI_MODEL", "gemini-main")
    monkeypatch.setattr(
        settings,
        "AGENT_GEMINI_MODEL",
        "gemini-agent",
    )

    client_constructor = Mock()
    monkeypatch.setattr(
        llm_module,
        "AsyncOpenAI",
        client_constructor,
    )

    service = llm_module.LLMService(
        model=settings.AGENT_GEMINI_MODEL,
        max_tokens=settings.AGENT_LLM_MAX_TOKENS,
        timeout=settings.AGENT_LLM_TIMEOUT,
    )

    assert service.model == "gemini-agent"
    assert service.max_tokens == settings.AGENT_LLM_MAX_TOKENS


def make_embedding_service():
    service = embedding_module.EmbeddingService.__new__(
        embedding_module.EmbeddingService
    )
    service.provider = "gemini"
    service.model = "gemini-embedding-001"
    service.batch_size = 32
    service.client = AsyncMock()
    return service


def make_embedding_response(values):
    response = Mock()
    response.json.return_value = {
        "embedding": {
            "values": values,
        }
    }
    response.raise_for_status = Mock()
    return response


@pytest.mark.asyncio
async def test_gemini_document_embedding_uses_retrieval_document(
    monkeypatch,
):
    monkeypatch.setattr(settings, "EMBEDDING_DIMENSION", 3)

    service = make_embedding_service()
    expected = [0.1, 0.2, 0.3]

    service.client.post.return_value = make_embedding_response(
        expected
    )

    result = await service.embed_documents(["sample document"])

    assert result == [expected]

    call = service.client.post.call_args
    assert call.args[0] == (
        "models/gemini-embedding-001:embedContent"
    )
    assert call.kwargs["json"]["taskType"] == "RETRIEVAL_DOCUMENT"
    assert call.kwargs["json"]["outputDimensionality"] == 3
    assert call.kwargs["json"]["content"]["parts"][0]["text"] == (
        "sample document"
    )


@pytest.mark.asyncio
async def test_gemini_query_embedding_uses_retrieval_query(
    monkeypatch,
):
    monkeypatch.setattr(settings, "EMBEDDING_DIMENSION", 3)

    service = make_embedding_service()
    expected = [0.4, 0.5, 0.6]

    service.client.post.return_value = make_embedding_response(
        expected
    )

    result = await service.embed_query("leave policy")

    assert result == expected

    call = service.client.post.call_args
    assert call.kwargs["json"]["taskType"] == "RETRIEVAL_QUERY"


@pytest.mark.asyncio
async def test_gemini_document_embeddings_preserve_order(
    monkeypatch,
):
    monkeypatch.setattr(settings, "EMBEDDING_DIMENSION", 3)

    service = make_embedding_service()

    async def fake_generate(text, task_type):
        values = {
            "first": [1.0, 0.0, 0.0],
            "second": [0.0, 1.0, 0.0],
            "third": [0.0, 0.0, 1.0],
        }
        return values[text]

    service._generate_gemini_embedding = fake_generate

    result = await service._generate_embeddings(
        ["first", "second", "third"],
        task_type="RETRIEVAL_DOCUMENT",
    )

    assert result == [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]


@pytest.mark.asyncio
async def test_gemini_embedding_dimension_mismatch(monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_DIMENSION", 768)

    service = make_embedding_service()
    service.client.post.return_value = make_embedding_response(
        [0.1, 0.2, 0.3]
    )

    with pytest.raises(
        ValueError,
        match="Embedding dimension mismatch",
    ):
        await service.embed_query("leave policy")


@pytest.mark.asyncio
async def test_gemini_embedding_empty_input():
    service = make_embedding_service()

    result = await service._generate_embeddings(
        [],
        task_type="RETRIEVAL_DOCUMENT",
    )

    assert result == []
    service.client.post.assert_not_called()


@pytest.mark.asyncio
async def test_gemini_embedding_health_check():
    service = make_embedding_service()

    response = Mock()
    response.raise_for_status = Mock()
    service.client.get.return_value = response

    await service.check_health()

    service.client.get.assert_awaited_once_with(
        "models/gemini-embedding-001"
    )


@pytest.mark.asyncio
async def test_gemini_embedding_close():
    import httpx

    service = make_embedding_service()
    service.client = httpx.AsyncClient()
    service.client.aclose = AsyncMock()

    await service.close()

    service.client.aclose.assert_awaited_once()