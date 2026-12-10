from dataclasses import dataclass


@dataclass(frozen=True)
class DenseResult:
    chunk_id: str
    content: str
    score: float


class DenseRetriever:

    def __init__(
        self,
        embedding_service,
        vector_store,
    ):
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    async def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[DenseResult]:

        query_embedding = (
            await self.embedding_service.embed_query(query)
        )

        results = await self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            threshold=-1.0,
        )

        return [
            DenseResult(
                chunk_id=result.chunk.id,
                content=result.chunk.content,
                score=result.score,
            )
            for result in results
        ]