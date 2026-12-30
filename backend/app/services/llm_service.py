
import asyncio
import logging
from typing import Any

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    AsyncOpenAI,
)

from backend.app.core.config import settings
from backend.app.agents.models import AgentLLMResponse, ToolCall


logger = logging.getLogger(__name__)

GEMINI_OPENAI_BASE_URL = (
    "https://generativelanguage.googleapis.com/v1beta/openai/"
)

GEMINI_REST_BASE_URL = (
    "https://generativelanguage.googleapis.com/v1beta/"
)


class LLMService:
    # Explicit retry policy for Gemini free-tier resilience.
    GEMINI_MAX_RETRIES = 2
    GEMINI_RETRY_BASE_DELAY = 0.5
    GEMINI_RETRY_MAX_DELAY = 4.0

    GEMINI_RETRYABLE_STATUS_CODES = {
        429, 500, 502, 503, 504,
    }

    def __init__(
        self,
        model: str | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
    ):
        self.provider = settings.LLM_PROVIDER
        self.max_tokens = (
            max_tokens
            if max_tokens is not None
            else settings.LLM_MAX_TOKENS
        )
        self.timeout = (
            timeout
            if timeout is not None
            else settings.LLM_TIMEOUT
        )

        if self.provider == "ollama":
            self.client = AsyncOpenAI(
                base_url=settings.OLLAMA_BASE_URL,
                api_key="ollama",
                timeout=self.timeout,
                max_retries=0,
            )
            self.model = model or settings.OLLAMA_MODEL

        elif self.provider == "openai":
            if not settings.OPENAI_API_KEY:
                raise ValueError("OpenAI API key is missing")

            self.client = AsyncOpenAI(
                api_key=settings.OPENAI_API_KEY,
                timeout=self.timeout,
                max_retries=0,
            )
            self.model = model or settings.OPENAI_MODEL

        elif self.provider == "gemini":
            if not settings.GEMINI_API_KEY:
                raise ValueError("Gemini API key is missing")

            self.client = AsyncOpenAI(
                api_key=settings.GEMINI_API_KEY,
                base_url=GEMINI_OPENAI_BASE_URL,
                timeout=self.timeout,
                max_retries=0,
            )
            self.model = model or settings.GEMINI_MODEL

        else:
            raise ValueError(
                f"Unsupported provider: {self.provider}"
            )

    @staticmethod
    def _retry_after(response: Any) -> float | None:
        """Extract a numeric Retry-After value when available."""
        try:
            value = response.headers.get("retry-after")
            if value is None:
                return None

            delay = float(value)
            if delay < 0:
                return None

            return delay
        except (AttributeError, TypeError, ValueError):
            return None

    async def _create_completion(
        self,
        **request_params: Any,
    ) -> Any:
        """Create a completion with bounded Gemini-only retries."""
        retries = (
            self.GEMINI_MAX_RETRIES
            if self.provider == "gemini"
            else 0
        )

        for attempt in range(retries + 1):
            try:
                return await (
                    self.client.chat.completions.create(
                        **request_params
                    )
                )

            except APIStatusError as exc:
                retryable = (
                    exc.status_code
                    in self.GEMINI_RETRYABLE_STATUS_CODES
                )

                if not retryable or attempt >= retries:
                    raise

                retry_after = self._retry_after(
                    exc.response
                )

            except APIConnectionError:
                if attempt >= retries:
                    raise

                retry_after = None

            delay = min(
                self.GEMINI_RETRY_BASE_DELAY * (2 ** attempt),
                self.GEMINI_RETRY_MAX_DELAY,
            )

            if retry_after is not None:
                delay = min(
                    retry_after,
                    self.GEMINI_RETRY_MAX_DELAY,
                )

            logger.warning(
                "Transient Gemini request failure; "
                "retrying | Attempt: %d/%d | Delay: %.2fs",
                attempt + 1,
                retries,
                delay,
            )

            await asyncio.sleep(delay)

        raise RuntimeError(
            "LLM completion retry loop exited unexpectedly"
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
                else self.max_tokens
            ),
        }

        if response_format is not None:
            request_params["response_format"] = response_format

        response = await self._create_completion(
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
                "LLM response truncated. Increase max_tokens."
            )

        if choice.finish_reason == "content_filter":
            raise RuntimeError(
                "LLM response was filtered by the provider"
            )

        content = choice.message.content

        if not content or not content.strip():
            raise RuntimeError("LLM returned empty content")

        return content.strip()

    async def generate_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AgentLLMResponse:
        request_params = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": (
                max_tokens
                if max_tokens is not None
                else self.max_tokens
            ),
        }

        if tools:
            request_params["tools"] = tools

        response = await self._create_completion(
            **request_params
        )

        if not response.choices:
            raise RuntimeError(
                "LLM returned no completion choices"
            )

        choice = response.choices[0]
        message = choice.message

        if choice.finish_reason == "length":
            raise RuntimeError(
                "Agent LLM response truncated"
            )

        if choice.finish_reason == "content_filter":
            raise RuntimeError(
                "Agent LLM response was filtered"
            )

        tool_calls = []

        for call in message.tool_calls or []:
            if call.type != "function":
                raise RuntimeError(
                    f"Unsupported tool call type: {call.type}"
                )

            tool_calls.append(
                ToolCall(
                    id=call.id,
                    name=call.function.name,
                    arguments=call.function.arguments,
                )
            )

        content = (
            message.content.strip()
            if message.content
            else None
        )

        if not content and not tool_calls:
            raise RuntimeError(
                "LLM returned neither content nor tool calls"
            )

        logger.debug(
            "Agent LLM generation completed | "
            "Provider: %s | Model: %s | "
            "Tool calls: %d | Finish reason: %s",
            self.provider,
            self.model,
            len(tool_calls),
            choice.finish_reason,
        )

        return AgentLLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason,
        )

    async def check_health(self) -> None:
        if self.provider == "gemini":
            async with httpx.AsyncClient(
                base_url=GEMINI_REST_BASE_URL,
                headers={
                    "x-goog-api-key": (
                        settings.GEMINI_API_KEY or ""
                    ),
                },
                timeout=3.0,
            ) as client:
                response = await client.get(
                    f"models/{self.model}"
                )
                response.raise_for_status()

            return

        await self.client.models.list()

    async def close(self) -> None:
        await self.client.close()


llm_service = LLMService()

if settings.LLM_PROVIDER == "ollama":
    agent_model = settings.AGENT_OLLAMA_MODEL
elif settings.LLM_PROVIDER == "openai":
    agent_model = settings.AGENT_OPENAI_MODEL
else:
    agent_model = settings.AGENT_GEMINI_MODEL

agent_llm_service = LLMService(
    model=agent_model,
    max_tokens=settings.AGENT_LLM_MAX_TOKENS,
    timeout=settings.AGENT_LLM_TIMEOUT,
)
