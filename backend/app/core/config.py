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


settings = Settings()