import asyncio
import math
from numbers import Real

import httpx
from openai import AsyncOpenAI

from backend.app.core.config import settings


GEMINI_REST_BASE_URL = (
    "https://generativelanguage.googleapis.com/v1beta/"
)

GEMINI_RETRYABLE_STATUS_CODES = {
    429,
    500,
    502,
    503,
    504,
}


class EmbeddingService:
    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        batch_size: int | None = None,
    ):
        self.provider = provider or settings.EMBEDDING_PROVIDER

        if model is not None:
            self.model = model
        elif self.provider == settings.EMBEDDING_PROVIDER:
            self.model = settings.EMBEDDING_MODEL
        elif self.provider == "ollama":
            self.model = "nomic-embed-text"
        elif self.provider == "openai":
            self.model = settings.OPENAI_EMBEDDING_MODEL
        elif self.provider == "gemini":
            self.model = settings.GEMINI_EMBEDDING_MODEL
        else:
            raise ValueError(
                f"Unsupported embedding provider: {self.provider}"
            )

        self.batch_size = (
            batch_size
            if batch_size is not None
            else settings.EMBEDDING_BATCH_SIZE
        )

        if self.batch_size <= 0:
            raise ValueError("Embedding batch size must be positive")

        self.client = None

        if self.provider == "ollama":
            self.client = httpx.AsyncClient(
                base_url=settings.EMBEDDING_BASE_URL,
                timeout=settings.EMBEDDING_TIMEOUT,
            )

        elif self.provider == "openai":
            if not settings.OPENAI_API_KEY:
                raise ValueError(
                    "OPENAI_API_KEY is required for OpenAI embeddings"
                )

            self.client = AsyncOpenAI(
                api_key=settings.OPENAI_API_KEY,
                timeout=settings.EMBEDDING_TIMEOUT,
                max_retries=0,
            )

        elif self.provider == "gemini":
            if not settings.GEMINI_API_KEY:
                raise ValueError(
                    "GEMINI_API_KEY is required for Gemini embeddings"
                )

            self.client = httpx.AsyncClient(
                base_url=GEMINI_REST_BASE_URL,
                headers={
                    "x-goog-api-key": settings.GEMINI_API_KEY,
                },
                timeout=settings.EMBEDDING_TIMEOUT,
            )

        else:
            raise ValueError(
                f"Unsupported embedding provider: {self.provider}"
            )

    @staticmethod
    def _retry_delay(
        retry_number: int,
        retry_after: str | None = None,
    ) -> float:
        maximum = settings.GEMINI_EMBEDDING_MAX_RETRY_DELAY

        if retry_after is not None:
            try:
                requested_delay = float(retry_after)
                if math.isfinite(requested_delay):
                    return min(max(requested_delay, 0.0), maximum)
            except (TypeError, ValueError):
                pass

        return min(float(2 ** retry_number), maximum)

    async def _post_gemini_with_retry(
        self,
        endpoint: str,
        payload: dict,
    ) -> httpx.Response:
        max_retries = settings.GEMINI_EMBEDDING_MAX_RETRIES

        for attempt in range(max_retries + 1):
            try:
                response = await self.client.post(
                    endpoint,
                    json=payload,
                )

                if (
                    response.status_code
                    in GEMINI_RETRYABLE_STATUS_CODES
                    and attempt < max_retries
                ):
                    delay = self._retry_delay(
                        retry_number=attempt,
                        retry_after=response.headers.get("Retry-After"),
                    )
                    await asyncio.sleep(delay)
                    continue

                response.raise_for_status()
                return response

            except httpx.TransportError:
                if attempt >= max_retries:
                    raise

                delay = self._retry_delay(attempt)
                await asyncio.sleep(delay)

            except httpx.HTTPStatusError as exc:
                # Authentication, permission, validation and other
                # non-retryable HTTP failures must fail immediately.
                raise exc

        raise RuntimeError("Gemini embedding retry loop exhausted")

    async def _generate_gemini_embedding(
        self,
        text: str,
        task_type: str,
    ) -> list[float]:
        response = await self._post_gemini_with_retry(
            endpoint=f"models/{self.model}:embedContent",
            payload={
                "model": f"models/{self.model}",
                "content": {
                    "parts": [{"text": text}],
                },
                "taskType": task_type,
                "outputDimensionality": settings.EMBEDDING_DIMENSION,
            },
        )

        payload = response.json()

        if not isinstance(payload, dict):
            raise ValueError(
                "Gemini returned an invalid embedding response"
            )

        embedding_data = payload.get("embedding")

        if not isinstance(embedding_data, dict):
            raise ValueError(
                "Gemini returned an invalid embedding response"
            )

        embedding = embedding_data.get("values")

        if not isinstance(embedding, list):
            raise ValueError(
                "Gemini returned an invalid embedding response"
            )

        return embedding

    @staticmethod
    def _validate_embeddings(
        embeddings: list[list[float]],
        expected_count: int,
    ) -> list[list[float]]:
        if len(embeddings) != expected_count:
            raise ValueError("Unexpected number of embeddings")

        validated = []

        for embedding in embeddings:
            if not isinstance(embedding, list):
                raise ValueError("Embedding must be a list")

            if len(embedding) != settings.EMBEDDING_DIMENSION:
                raise ValueError(
                    "Embedding dimension mismatch: "
                    f"expected {settings.EMBEDDING_DIMENSION}, "
                    f"received {len(embedding)}"
                )

            vector = []

            for value in embedding:
                if isinstance(value, bool) or not isinstance(value, Real):
                    raise ValueError(
                        "Embedding values must be numeric"
                    )

                numeric_value = float(value)

                if not math.isfinite(numeric_value):
                    raise ValueError(
                        "Embedding values must be finite"
                    )

                vector.append(numeric_value)

            if not any(value != 0.0 for value in vector):
                raise ValueError(
                    "Embedding vector must not be zero"
                )

            validated.append(vector)

        return validated

    async def _generate_embeddings(
        self,
        texts: list[str],
        task_type: str | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []

        if self.provider == "ollama":
            response = await self.client.post(
                "/api/embed",
                json={
                    "model": self.model,
                    "input": texts,
                    "truncate": False,
                },
            )
            response.raise_for_status()
            embeddings = response.json()["embeddings"]

        elif self.provider == "openai":
            response = await self.client.embeddings.create(
                model=self.model,
                input=texts,
                dimensions=settings.EMBEDDING_DIMENSION,
            )
            embeddings = [
                item.embedding for item in response.data
            ]

        elif self.provider == "gemini":
            if task_type not in {
                "RETRIEVAL_DOCUMENT",
                "RETRIEVAL_QUERY",
            }:
                raise ValueError(
                    "Gemini embeddings require a retrieval task type"
                )

            semaphore = asyncio.Semaphore(
                settings.GEMINI_EMBEDDING_MAX_CONCURRENCY
            )

            async def generate_one(text: str) -> list[float]:
                async with semaphore:
                    return await self._generate_gemini_embedding(
                        text=text,
                        task_type=task_type,
                    )

            embeddings = await asyncio.gather(
                *(generate_one(text) for text in texts)
            )

        else:
            raise ValueError(
                f"Unsupported embedding provider: {self.provider}"
            )

        return self._validate_embeddings(
            embeddings=embeddings,
            expected_count=len(texts),
        )

    async def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        embeddings = []

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]

            if self.provider == "ollama":
                batch = [
                    f"search_document: {text}"
                    for text in batch
                ]

            if self.provider == "gemini":
                batch_embeddings = await self._generate_embeddings(
                    batch,
                    task_type="RETRIEVAL_DOCUMENT",
                )
            else:
                batch_embeddings = await self._generate_embeddings(batch)

            embeddings.extend(batch_embeddings)

        return embeddings

    async def embed_query(self, query: str) -> list[float]:
        if self.provider == "ollama":
            query = f"search_query: {query}"

        if self.provider == "gemini":
            embeddings = await self._generate_embeddings(
                [query],
                task_type="RETRIEVAL_QUERY",
            )
        else:
            embeddings = await self._generate_embeddings([query])

        return embeddings[0]

    async def check_health(self) -> None:
        if self.provider == "ollama":
            response = await self.client.get("/api/tags")
            response.raise_for_status()

        elif self.provider == "openai":
            await self.client.models.list()

        elif self.provider == "gemini":
            response = await self.client.get(
                f"models/{self.model}"
            )
            response.raise_for_status()

    async def close(self) -> None:
        if self.client is None:
            return

        if isinstance(self.client, httpx.AsyncClient):
            await self.client.aclose()
        else:
            await self.client.close()


embedding_service = EmbeddingService()
