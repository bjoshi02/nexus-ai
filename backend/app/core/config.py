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


settings = Settings()