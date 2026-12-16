from openai import AsyncOpenAI
from backend.app.core.config import settings
import logging

from typing import Any
from openai import AsyncOpenAI
from backend.app.core.config import settings

logger = logging.getLogger(__name__)


class LLMService:

    def __init__(self):

        self.provider = settings.LLM_PROVIDER

        if self.provider == "ollama":

            self.client = AsyncOpenAI(
                base_url=settings.OLLAMA_BASE_URL,
                api_key="ollama",
                timeout=settings.LLM_TIMEOUT,
                max_retries=0
            )

            self.model = settings.OLLAMA_MODEL

        elif self.provider == "openai":

            if not settings.OPENAI_API_KEY:
                raise ValueError("OpenAI API key is missing")

            self.client = AsyncOpenAI(
                api_key=settings.OPENAI_API_KEY,
                timeout=settings.LLM_TIMEOUT,
                max_retries=0
            )

            self.model = settings.OPENAI_MODEL

        else:
            raise ValueError(
                f"Unsupported provider: {self.provider}"
            )

    async def generate_response(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> str:

        if system_prompt is None:
            system_prompt = (
                "You are NexusAI, a helpful and accurate "
                "AI assistant. If you are unsure about "
                "something, acknowledge your uncertainty."
            )

        request_params = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            "temperature": (
                temperature
                if temperature is not None
                else settings.LLM_TEMPERATURE
            ),
            "max_tokens": (
                max_tokens
                if max_tokens is not None
                else settings.LLM_MAX_TOKENS
            ),
        }

        if response_format is not None:
            request_params["response_format"] = (
                response_format
            )

        response = await self.client.chat.completions.create(
            **request_params
        )

        if not response.choices:
            raise RuntimeError(
                "LLM returned no completion choices"
            )

        choice = response.choices[0]

        logger.debug(
            "LLM generation completed | "
            "Provider: %s | Model: %s | Finish reason: %s",
            self.provider,
            self.model,
            choice.finish_reason,
        )

        if choice.finish_reason == "length":
            raise RuntimeError(
                "LLM response truncated. "
                "Increase max_tokens."
            )

        content = choice.message.content

        if not content or not content.strip():
            raise RuntimeError(
                "LLM returned empty content"
            )

        return content.strip()


llm_service = LLMService()
