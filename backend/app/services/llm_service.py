
import logging
from typing import Any

from openai import AsyncOpenAI

from backend.app.core.config import settings
from backend.app.agents.models import (
    AgentLLMResponse,
    ToolCall,
)


logger = logging.getLogger(__name__)


class LLMService:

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

            self.model = (
                model or settings.OLLAMA_MODEL
            )

        elif self.provider == "openai":
            if not settings.OPENAI_API_KEY:
                raise ValueError(
                    "OpenAI API key is missing"
                )

            self.client = AsyncOpenAI(
                api_key=settings.OPENAI_API_KEY,
                timeout=self.timeout,
                max_retries=0,
            )

            self.model = (
                model or settings.OPENAI_MODEL
            )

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
                else self.max_tokens
            ),
        }

        if response_format is not None:
            request_params["response_format"] = (
                response_format
            )

        response = (
            await self.client.chat.completions.create(
                **request_params
            )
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

        response = (
            await self.client.chat.completions.create(
                **request_params
            )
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


llm_service = LLMService()


agent_llm_service = LLMService(
    model=(
        settings.AGENT_OLLAMA_MODEL
        if settings.LLM_PROVIDER == "ollama"
        else settings.AGENT_OPENAI_MODEL
    ),
    max_tokens=settings.AGENT_LLM_MAX_TOKENS,
    timeout=settings.AGENT_LLM_TIMEOUT,
)
