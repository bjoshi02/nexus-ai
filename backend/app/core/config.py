import os
from dotenv import load_dotenv

load_dotenv()


class Settings:

    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")

    OLLAMA_BASE_URL = os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434/v1"
    )

    OLLAMA_MODEL = os.getenv(
        "OLLAMA_MODEL", "llama3.1:8b"
    )

    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

    OPENAI_MODEL = os.getenv(
        "OPENAI_MODEL", "gpt-4o-mini"
    )

    LLM_TEMPERATURE = float(
        os.getenv("LLM_TEMPERATURE", "0.2")
    )

    LLM_MAX_TOKENS = int(
        os.getenv("LLM_MAX_TOKENS", "1024")
    )

    LLM_TIMEOUT = float(
        os.getenv("LLM_TIMEOUT", "120")
    )

    AGENT_OLLAMA_MODEL = os.getenv(
        "AGENT_OLLAMA_MODEL",
        OLLAMA_MODEL,
    )

    AGENT_OPENAI_MODEL = os.getenv(
        "AGENT_OPENAI_MODEL",
        OPENAI_MODEL,
    )

    AGENT_LLM_MAX_TOKENS = int(
        os.getenv("AGENT_LLM_MAX_TOKENS", "4096")
    )

    AGENT_LLM_TIMEOUT = float(
        os.getenv("AGENT_LLM_TIMEOUT", "180")
    )

    AGENT_ENGINE = os.getenv(
        "AGENT_ENGINE",
        "langgraph",
    ).strip().lower()

    EMBEDDING_MODEL = os.getenv(
        "EMBEDDING_MODEL", "nomic-embed-text"
    )

    EMBEDDING_BASE_URL = os.getenv(
        "EMBEDDING_BASE_URL",
        "http://localhost:11434"
    )

    EMBEDDING_BATCH_SIZE = int(
        os.getenv("EMBEDDING_BATCH_SIZE", "32")
    )

    EMBEDDING_TIMEOUT = float(
        os.getenv("EMBEDDING_TIMEOUT", "120")
    )

    RAG_CHUNK_SIZE = int(
        os.getenv("RAG_CHUNK_SIZE", "1000")
    )

    RAG_CHUNK_OVERLAP = int(
        os.getenv("RAG_CHUNK_OVERLAP", "200")
    )

    RAG_TOP_K = int(
        os.getenv("RAG_TOP_K", "3")
    )

    RAG_SIMILARITY_THRESHOLD = float(
        os.getenv("RAG_SIMILARITY_THRESHOLD", "0.0")
    )

    POSTGRES_HOST = os.getenv(
        "POSTGRES_HOST", "localhost"
    )

    POSTGRES_PORT = int(
        os.getenv("POSTGRES_PORT", "5432")
    )

    POSTGRES_DB = os.getenv(
        "POSTGRES_DB", "nexusai"
    )

    POSTGRES_USER = os.getenv(
        "POSTGRES_USER", "nexus_user"
    )

    POSTGRES_PASSWORD = os.getenv(
        "POSTGRES_PASSWORD", ""
    )

    DB_POOL_MIN_SIZE = int(
        os.getenv("DB_POOL_MIN_SIZE", "1")
    )

    DB_POOL_MAX_SIZE = int(
        os.getenv("DB_POOL_MAX_SIZE", "5")
    )

    EMBEDDING_DIMENSION = int(
        os.getenv("EMBEDDING_DIMENSION", "768")
    )

    HNSW_EF_SEARCH = int(
        os.getenv("HNSW_EF_SEARCH", "40")
    )

    RAG_CHUNK_SIZE_TOKENS = int(
        os.getenv("RAG_CHUNK_SIZE_TOKENS", "400")
    )

    RAG_CHUNK_OVERLAP_TOKENS = int(
        os.getenv("RAG_CHUNK_OVERLAP_TOKENS", "60")
    )

    RAG_QUERY_REWRITE_ENABLED: bool = True

    RAG_QUERY_DOMAIN: str = ""

    RAG_QUERY_TRANSFORM_TEMPERATURE: float = 0.0

    RAG_QUERY_REWRITE_MAX_TOKENS: int = 128

    RAG_QUERY_EXPANSION_MAX_TOKENS: int = 256

    RAG_CONTEXT_OPTIMIZATION_ENABLED: bool = (
        os.getenv(
            "RAG_CONTEXT_OPTIMIZATION_ENABLED",
            "true",
        ).lower() == "true"
    )

    RAG_CONTEXT_DEDUP_ENABLED: bool = (
        os.getenv(
            "RAG_CONTEXT_DEDUP_ENABLED",
            "true",
        ).lower() == "true"
    )

    RAG_CONTEXT_COMPRESSION_ENABLED: bool = (
        os.getenv(
            "RAG_CONTEXT_COMPRESSION_ENABLED",
            "false",
        ).lower() == "true"
    )

    RAG_CONTEXT_MAX_TOKENS: int = int(
        os.getenv(
            "RAG_CONTEXT_MAX_TOKENS",
            "2048",
        )
    )

    RAG_CITATION_VALIDATION_ENABLED: bool = True

    RAG_REQUIRE_CITATIONS: bool = True

    RAG_CITATION_RETRY_ENABLED: bool = True

    RAG_QUERY_DECOMPOSITION_ENABLED: bool = True

    RAG_DECOMPOSITION_PER_QUERY_K: int = 5

settings = Settings()