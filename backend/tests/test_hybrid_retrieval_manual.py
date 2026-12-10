import asyncio

from backend.app.database.connection import database

from backend.app.rag.rag_pipeline import (
    hybrid_retriever,
)

from backend.app.services.embedding_service import (
    embedding_service,
)


async def main():

    await database.connect()

    try:

        results = await hybrid_retriever.search(
            query="What is HNSW?",
            top_k=5,
            threshold=-1.0,
        )

        for index, result in enumerate(
            results,
            start=1,
        ):
            print(f"\nRank: {index}")

            print(f"Chunk ID: {result.chunk_id}")

            print(f"Source: {result.chunk.source}")

            print(f"Page: {result.chunk.page_number}")

            print(f"RRF score: {result.score:.6f}")

            print(f"Ranks: {result.ranks}")

            print(
                f"Retrieval scores: "
                f"{result.retrieval_scores}"
            )

            print(
                f"Content: {result.content[:200]}"
            )

    finally:

        await database.close()
        await embedding_service.close()


if __name__ == "__main__":
    asyncio.run(main())