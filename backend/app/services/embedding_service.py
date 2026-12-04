
import httpx

from backend.app.core.config import settings


class EmbeddingService:

    def __init__(self):

        self.model = settings.EMBEDDING_MODEL
        self.batch_size = settings.EMBEDDING_BATCH_SIZE

        self.client = httpx.AsyncClient(
            base_url=settings.EMBEDDING_BASE_URL,
            timeout=settings.EMBEDDING_TIMEOUT
        )

    async def _generate_embeddings(
        self,
        texts: list[str]
    ) -> list[list[float]]:

        if not texts:
            return []

        response = await self.client.post(
            "/api/embed",
            json={
                "model": self.model,
                "input": texts,
                "truncate": False
            }
        )

        response.raise_for_status()

        embeddings = response.json()["embeddings"]

        if len(embeddings) != len(texts):
            raise ValueError(
                "Unexpected number of embeddings"
            )

        return embeddings

    async def embed_documents(
        self,
        texts: list[str]
    ) -> list[list[float]]:

        embeddings = []

        for start in range(
            0, len(texts), self.batch_size
        ):

            batch = texts[
                start:start + self.batch_size
            ]

            prefixed_batch = [
                f"search_document: {text}"
                for text in batch
            ]

            batch_embeddings = (
                await self._generate_embeddings(
                    prefixed_batch
                )
            )

            embeddings.extend(batch_embeddings)

        return embeddings

    async def embed_query(
        self,
        query: str
    ) -> list[float]:

        embeddings = await self._generate_embeddings(
            [f"search_query: {query}"]
        )

        return embeddings[0]

    async def close(self):

        await self.client.aclose()


embedding_service = EmbeddingService()