
import httpx
from openai import AsyncOpenAI

from backend.app.core.config import settings


class EmbeddingService:

    def __init__(self):
        self.provider = settings.EMBEDDING_PROVIDER
        self.model = settings.EMBEDDING_MODEL
        self.batch_size = settings.EMBEDDING_BATCH_SIZE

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

        else:
            raise ValueError(
                f"Unsupported embedding provider: {self.provider}"
            )

    async def _generate_embeddings(
        self,
        texts: list[str],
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

        else:
            response = await self.client.embeddings.create(
                model=self.model,
                input=texts,
                dimensions=settings.EMBEDDING_DIMENSION,
            )
            embeddings = [
                item.embedding for item in response.data
            ]

        if len(embeddings) != len(texts):
            raise ValueError("Unexpected number of embeddings")

        for embedding in embeddings:
            if len(embedding) != settings.EMBEDDING_DIMENSION:
                raise ValueError(
                    "Embedding dimension mismatch: "
                    f"expected {settings.EMBEDDING_DIMENSION}, "
                    f"received {len(embedding)}"
                )

        return embeddings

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

            batch_embeddings = await self._generate_embeddings(batch)
            embeddings.extend(batch_embeddings)

        return embeddings

    async def embed_query(self, query: str) -> list[float]:
        if self.provider == "ollama":
            query = f"search_query: {query}"

        embeddings = await self._generate_embeddings([query])
        return embeddings[0]

    async def check_health(self) -> None:
        if self.provider == "ollama":
            response = await self.client.get("/api/tags")
            response.raise_for_status()
        else:
            await self.client.models.list()

    async def close(self) -> None:
        if self.client is None:
            return

        if self.provider == "ollama":
            await self.client.aclose()
        else:
            await self.client.close()


embedding_service = EmbeddingService()
