from typing import Literal
from math import isfinite
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
        hide_input_in_errors=True,
    )

    # Application environment
    ENVIRONMENT: Literal["development", "production"] = "development"

    # LLM configuration
    LLM_PROVIDER: Literal["ollama", "openai", "gemini"] = "ollama"

    OLLAMA_BASE_URL: str = "http://localhost:11434/v1"
    OLLAMA_MODEL: str = "llama3.1:8b"

    OPENAI_API_KEY: str | None = Field(default=None, repr=False)
    OPENAI_MODEL: str = "gpt-4o-mini"

    GEMINI_API_KEY: str | None = Field(default=None, repr=False)
    GEMINI_MODEL: str = "gemini-3.8-flash"

    LLM_TEMPERATURE: float = 0.2
    LLM_MAX_TOKENS: int = 1024
    LLM_TIMEOUT: float = 120.0

    # Agent LLM configuration
    AGENT_OLLAMA_MODEL: str | None = None
    AGENT_OPENAI_MODEL: str | None = None
    AGENT_GEMINI_MODEL: str | None = None
    AGENT_LLM_MAX_TOKENS: int = 4096
    AGENT_LLM_TIMEOUT: float = 180.0
    AGENT_ENGINE: Literal["custom", "langgraph"] = "langgraph"
    NEXUSAI_APPROVAL_DEMO: bool = False

    # Embedding configuration
    EMBEDDING_PROVIDER: Literal["ollama", "openai", "gemini"] = "ollama"
    EMBEDDING_MODEL: str = "nomic-embed-text"
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
    GEMINI_EMBEDDING_MODEL: str = "gemini-embedding-001"
    EMBEDDING_BASE_URL: str = "http://localhost:11434"

    EMBEDDING_BATCH_SIZE: int = 32
    EMBEDDING_TIMEOUT: float = 120.0
    EMBEDDING_DIMENSION: int = 768
    GEMINI_EMBEDDING_MAX_RETRIES: int = 3
    GEMINI_EMBEDDING_MAX_CONCURRENCY: int = 4
    GEMINI_EMBEDDING_MAX_RETRY_DELAY: float = 8.0

    # RAG retrieval and chunking
    RERANKER_ENABLED: bool = True
    RAG_CHUNK_SIZE: int = 1000
    RAG_CHUNK_OVERLAP: int = 200
    RAG_TOP_K: int = 3
    RAG_SIMILARITY_THRESHOLD: float = 0.0
    RAG_CHUNK_SIZE_TOKENS: int = 400
    RAG_CHUNK_OVERLAP_TOKENS: int = 60
    HNSW_EF_SEARCH: int = 40

    # Query transformation
    RAG_QUERY_REWRITE_ENABLED: bool = True
    RAG_QUERY_DOMAIN: str = ""
    RAG_QUERY_TRANSFORM_TEMPERATURE: float = 0.0
    RAG_QUERY_REWRITE_MAX_TOKENS: int = 128
    RAG_QUERY_EXPANSION_MAX_TOKENS: int = 256
    RAG_QUERY_DECOMPOSITION_ENABLED: bool = True
    RAG_DECOMPOSITION_PER_QUERY_K: int = 5

    # Context optimization and citations
    RAG_CONTEXT_OPTIMIZATION_ENABLED: bool = True
    RAG_CONTEXT_DEDUP_ENABLED: bool = True
    RAG_CONTEXT_COMPRESSION_ENABLED: bool = False
    RAG_CONTEXT_MAX_TOKENS: int = 2048
    RAG_CITATION_VALIDATION_ENABLED: bool = True
    RAG_REQUIRE_CITATIONS: bool = True
    RAG_CITATION_RETRY_ENABLED: bool = True

    # PostgreSQL
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "nexusai"
    POSTGRES_USER: str = "nexus_user"
    POSTGRES_PASSWORD: str = Field(default="", repr=False)

    POSTGRES_SSLMODE: Literal[
        "disable",
        "allow",
        "prefer",
        "require",
        "verify-ca",
        "verify-full",
    ] = "prefer"

    # Database connection pool
    DB_POOL_MIN_SIZE: int = 1
    DB_POOL_MAX_SIZE: int = 5

    # HTTP configuration
    CORS_ORIGINS: str = (
        "http://localhost:3000,http://127.0.0.1:3000"
    )

    @field_validator("ENVIRONMENT", mode="before")
    @classmethod
    def normalize_environment(cls, value: str) -> str:
        return str(value).strip().lower()

    @field_validator("AGENT_ENGINE", mode="before")
    @classmethod
    def normalize_agent_engine(cls, value: str) -> str:
        return str(value).strip().lower()

    @field_validator("EMBEDDING_PROVIDER", mode="before")
    @classmethod
    def normalize_embedding_provider(cls, value: str) -> str:
        return str(value).strip().lower()

    @field_validator("LLM_PROVIDER", mode="before")
    @classmethod
    def normalize_llm_provider(cls, value: str) -> str:
        return str(value).strip().lower()

    @field_validator(
        "OLLAMA_BASE_URL",
        "EMBEDDING_BASE_URL",
        "POSTGRES_HOST",
        "POSTGRES_DB",
        "POSTGRES_USER",
        "OLLAMA_MODEL",
        "OPENAI_MODEL",
        "GEMINI_MODEL",
        "EMBEDDING_MODEL",
        "OPENAI_EMBEDDING_MODEL",
        "GEMINI_EMBEDDING_MODEL",
        mode="before",
    )
    @classmethod
    def reject_blank_required_strings(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("This setting must not be blank")
        return value.strip()

    @field_validator("AGENT_GEMINI_MODEL", mode="before")
    @classmethod
    def normalize_optional_agent_gemini_model(
        cls, value: str | None
    ) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError("AGENT_GEMINI_MODEL must not be blank")
        return value.strip()

    @field_validator(
        "LLM_MAX_TOKENS",
        "AGENT_LLM_MAX_TOKENS",
        "EMBEDDING_BATCH_SIZE",
        "EMBEDDING_DIMENSION",
        "GEMINI_EMBEDDING_MAX_CONCURRENCY",
        "RAG_CHUNK_SIZE",
        "RAG_TOP_K",
        "RAG_CHUNK_SIZE_TOKENS",
        "RAG_CONTEXT_MAX_TOKENS",
        "RAG_QUERY_REWRITE_MAX_TOKENS",
        "RAG_QUERY_EXPANSION_MAX_TOKENS",
        "RAG_DECOMPOSITION_PER_QUERY_K",
        "HNSW_EF_SEARCH",
        "POSTGRES_PORT",
        "DB_POOL_MIN_SIZE",
        "DB_POOL_MAX_SIZE",
    )
    @classmethod
    def validate_positive_integers(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("Value must be greater than zero")
        return value

    @field_validator("GEMINI_EMBEDDING_MAX_RETRIES")
    @classmethod
    def validate_non_negative_retries(cls, value: int) -> int:
        if value < 0:
            raise ValueError("Gemini embedding retries cannot be negative")
        return value

    @field_validator(
        "LLM_TIMEOUT",
        "AGENT_LLM_TIMEOUT",
        "EMBEDDING_TIMEOUT",
        "GEMINI_EMBEDDING_MAX_RETRY_DELAY",
    )
    @classmethod
    def validate_positive_timeouts(cls, value: float) -> float:
        if not isfinite(value) or value <= 0:
            raise ValueError("Value must be finite and greater than zero")
        return value

    @field_validator(
        "AGENT_OLLAMA_MODEL",
        "AGENT_OPENAI_MODEL",
        mode="before",
    )
    @classmethod
    def normalize_optional_agent_models(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Agent model overrides must not be blank")
        return value.strip()

    @field_validator("LLM_TEMPERATURE", "RAG_QUERY_TRANSFORM_TEMPERATURE")
    @classmethod
    def validate_temperature(cls, value: float) -> float:
        if not isfinite(value) or not 0.0 <= value <= 2.0:
            raise ValueError("Temperature must be finite and between 0 and 2")
        return value

    @field_validator("RAG_SIMILARITY_THRESHOLD")
    @classmethod
    def validate_similarity_threshold(cls, value: float) -> float:
        if not isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(
                "Similarity threshold must be finite and between 0 and 1"
            )
        return value

    @field_validator("RAG_CHUNK_OVERLAP", "RAG_CHUNK_OVERLAP_TOKENS")
    @classmethod
    def validate_non_negative_overlaps(cls, value: int) -> int:
        if value < 0:
            raise ValueError("Chunk overlap cannot be negative")
        return value

    @field_validator(
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "POSTGRES_PASSWORD",
        mode="before",
    )
    @classmethod
    def normalize_optional_secrets(
        cls, value: str | None
    ) -> str | None:
        if value is None:
            return None
        return value.strip()

    @model_validator(mode="after")
    def validate_configuration(self):
        if self.AGENT_OLLAMA_MODEL is None:
            self.AGENT_OLLAMA_MODEL = self.OLLAMA_MODEL

        if self.AGENT_OPENAI_MODEL is None:
            self.AGENT_OPENAI_MODEL = self.OPENAI_MODEL

        if self.AGENT_GEMINI_MODEL is None:
            self.AGENT_GEMINI_MODEL = self.GEMINI_MODEL

        if self.RAG_CHUNK_OVERLAP >= self.RAG_CHUNK_SIZE:
            raise ValueError(
                "RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE"
            )

        if self.RAG_CHUNK_OVERLAP_TOKENS >= self.RAG_CHUNK_SIZE_TOKENS:
            raise ValueError(
                "RAG_CHUNK_OVERLAP_TOKENS must be smaller than "
                "RAG_CHUNK_SIZE_TOKENS"
            )

        if self.DB_POOL_MAX_SIZE < self.DB_POOL_MIN_SIZE:
            raise ValueError(
                "DB_POOL_MAX_SIZE must be greater than or equal to "
                "DB_POOL_MIN_SIZE"
            )

        if self.POSTGRES_PORT > 65535:
            raise ValueError("POSTGRES_PORT must not exceed 65535")

        if self.EMBEDDING_PROVIDER == "openai":
            self.EMBEDDING_MODEL = self.OPENAI_EMBEDDING_MODEL
        elif self.EMBEDDING_PROVIDER == "gemini":
            self.EMBEDDING_MODEL = self.GEMINI_EMBEDDING_MODEL

        if (
            self.LLM_PROVIDER == "openai"
            or self.EMBEDDING_PROVIDER == "openai"
        ) and not self.OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY is required when an OpenAI provider is selected"
            )

        if (
            self.LLM_PROVIDER == "gemini"
            or self.EMBEDDING_PROVIDER == "gemini"
        ) and not self.GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY is required when a Gemini provider is selected"
            )

        if self.ENVIRONMENT == "production":
            if not self.POSTGRES_PASSWORD:
                raise ValueError(
                    "POSTGRES_PASSWORD is required in production"
                )

            if not self.cors_origins:
                raise ValueError(
                    "CORS_ORIGINS must contain at least one origin "
                    "in production"
                )

            for origin in self.cors_origins:
                if not origin.startswith("https://"):
                    raise ValueError(
                        "Production CORS origins must use HTTPS"
                    )
                if "*" in origin:
                    raise ValueError(
                        "Wildcard CORS origins are not allowed in production"
                    )

        return self

    @property
    def cors_origins(self) -> list[str]:
        """Return normalized CORS origins from the comma-separated setting."""
        return [
            origin.strip().rstrip("/")
            for origin in self.CORS_ORIGINS.split(",")
            if origin.strip()
        ]


settings = Settings()