import pytest

from pydantic import ValidationError

from backend.app.core.config import Settings


def make_settings(**overrides) -> Settings:
    """Build isolated settings without reading the local .env file."""
    return Settings(_env_file=None, **overrides)


def test_development_defaults_are_valid():
    config = make_settings()

    assert config.ENVIRONMENT == "development"
    assert config.LLM_PROVIDER == "ollama"
    assert config.AGENT_ENGINE == "langgraph"
    assert config.AGENT_OLLAMA_MODEL == config.OLLAMA_MODEL
    assert config.AGENT_OPENAI_MODEL == config.OPENAI_MODEL
    assert config.cors_origins == [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]


def test_boolean_environment_settings_are_parsed():
    config = make_settings(
        RAG_QUERY_REWRITE_ENABLED="false",
        RAG_CONTEXT_OPTIMIZATION_ENABLED="false",
        RAG_CITATION_VALIDATION_ENABLED="true",
        NEXUSAI_APPROVAL_DEMO="true",
    )

    assert config.RAG_QUERY_REWRITE_ENABLED is False
    assert config.RAG_CONTEXT_OPTIMIZATION_ENABLED is False
    assert config.RAG_CITATION_VALIDATION_ENABLED is True
    assert config.NEXUSAI_APPROVAL_DEMO is True


def test_openai_provider_requires_api_key():
    with pytest.raises(
        ValidationError,
        match="OPENAI_API_KEY is required",
    ):
        make_settings(LLM_PROVIDER="openai")


def test_openai_provider_accepts_api_key():
    config = make_settings(
        LLM_PROVIDER="openai",
        OPENAI_API_KEY="test-api-key",
    )

    assert config.LLM_PROVIDER == "openai"


def test_invalid_agent_engine_is_rejected():
    with pytest.raises(ValidationError):
        make_settings(AGENT_ENGINE="unsupported")


def test_invalid_numeric_ranges_are_rejected():
    with pytest.raises(ValidationError):
        make_settings(LLM_TEMPERATURE=3.0)

    with pytest.raises(ValidationError):
        make_settings(RAG_SIMILARITY_THRESHOLD=1.5)

    with pytest.raises(ValidationError):
        make_settings(LLM_TIMEOUT=0)


def test_invalid_chunk_overlap_is_rejected():
    with pytest.raises(
        ValidationError,
        match="RAG_CHUNK_OVERLAP must be smaller",
    ):
        make_settings(
            RAG_CHUNK_SIZE=100,
            RAG_CHUNK_OVERLAP=100,
        )


def test_invalid_database_pool_configuration_is_rejected():
    with pytest.raises(
        ValidationError,
        match="DB_POOL_MAX_SIZE",
    ):
        make_settings(
            DB_POOL_MIN_SIZE=10,
            DB_POOL_MAX_SIZE=5,
        )


def test_production_requires_database_password():
    with pytest.raises(
        ValidationError,
        match="POSTGRES_PASSWORD is required",
    ):
        make_settings(
            ENVIRONMENT="production",
            CORS_ORIGINS="https://app.example.com",
        )


def test_production_accepts_valid_configuration():
    config = make_settings(
        ENVIRONMENT="production",
        POSTGRES_PASSWORD="test-database-password",
        CORS_ORIGINS="https://app.example.com",
    )

    assert config.ENVIRONMENT == "production"
    assert config.cors_origins == ["https://app.example.com"]


def test_production_rejects_http_cors_origin():
    with pytest.raises(
        ValidationError,
        match="Production CORS origins must use HTTPS",
    ):
        make_settings(
            ENVIRONMENT="production",
            POSTGRES_PASSWORD="test-database-password",
            CORS_ORIGINS="http://app.example.com",
        )


def test_production_rejects_wildcard_cors_origin():
    with pytest.raises(
        ValidationError,
        match="Wildcard CORS origins",
    ):
        make_settings(
            ENVIRONMENT="production",
            POSTGRES_PASSWORD="test-database-password",
            CORS_ORIGINS="https://*.example.com",
        )


def test_secret_values_are_not_in_settings_repr():
    config = make_settings(
        OPENAI_API_KEY="test-api-key",
        POSTGRES_PASSWORD="test-database-password",
    )

    representation = repr(config)

    assert "test-api-key" not in representation
    assert "test-database-password" not in representation

def test_default_embedding_provider_is_ollama():
    config = make_settings()

    assert config.EMBEDDING_PROVIDER == "ollama"
    assert config.EMBEDDING_MODEL == "nomic-embed-text"


def test_openai_embedding_provider_requires_api_key():
    with pytest.raises(
        ValidationError,
        match="OPENAI_API_KEY is required",
    ):
        make_settings(EMBEDDING_PROVIDER="openai")


def test_openai_embedding_provider_uses_openai_model():
    config = make_settings(
        EMBEDDING_PROVIDER="openai",
        OPENAI_API_KEY="test-api-key",
    )

    assert config.EMBEDDING_PROVIDER == "openai"
    assert config.EMBEDDING_MODEL == "text-embedding-3-small"
    assert config.EMBEDDING_DIMENSION == 768


def test_embedding_provider_is_normalized():
    config = make_settings(
        EMBEDDING_PROVIDER="OPENAI",
        OPENAI_API_KEY="test-api-key",
    )

    assert config.EMBEDDING_PROVIDER == "openai"


def test_invalid_embedding_provider_is_rejected():
    with pytest.raises(ValidationError):
        make_settings(EMBEDDING_PROVIDER="unsupported")

def test_reranker_is_enabled_by_default():
    config = make_settings()
    assert config.RERANKER_ENABLED is True


def test_reranker_can_be_disabled():
    config = make_settings(RERANKER_ENABLED="false")
    assert config.RERANKER_ENABLED is False

@pytest.mark.parametrize(
    "field",
    [
        "LLM_TIMEOUT",
        "AGENT_LLM_TIMEOUT",
        "EMBEDDING_TIMEOUT",
        "GEMINI_EMBEDDING_MAX_RETRY_DELAY",
        "LLM_TEMPERATURE",
        "RAG_QUERY_TRANSFORM_TEMPERATURE",
        "RAG_SIMILARITY_THRESHOLD",
    ],
)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numeric_settings_are_rejected(field, value):
    with pytest.raises(ValidationError):
        make_settings(**{field: value})


@pytest.mark.parametrize(
    "field",
    ["AGENT_OLLAMA_MODEL", "AGENT_OPENAI_MODEL"],
)
@pytest.mark.parametrize("value", ["", "   "])
def test_blank_optional_agent_models_are_rejected(field, value):
    with pytest.raises(ValidationError):
        make_settings(**{field: value})


def test_optional_agent_models_are_normalized():
    config = make_settings(
        AGENT_OLLAMA_MODEL="  qwen3:8b  ",
        AGENT_OPENAI_MODEL="  custom-model  ",
    )
    assert config.AGENT_OLLAMA_MODEL == "qwen3:8b"
    assert config.AGENT_OPENAI_MODEL == "custom-model"