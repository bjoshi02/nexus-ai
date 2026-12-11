
from openai import AsyncOpenAI
from backend.app.core.config import settings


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
    ) -> str | None:

        if system_prompt is None:
            system_prompt = (
                "You are NexusAI, a helpful and accurate "
                "AI assistant. If you are unsure about "
                "something, acknowledge your uncertainty."
            )

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            temperature=(
                temperature
                if temperature is not None
                else settings.LLM_TEMPERATURE
            ),
            max_tokens=(
                max_tokens
                if max_tokens is not None
                else settings.LLM_MAX_TOKENS
            ),
        )

        return response.choices[0].message.content


llm_service = LLMService()
