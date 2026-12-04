import asyncio
import numpy as np

from backend.app.services.embedding_service import (
    embedding_service
)


async def main():

    try:

        documents = [
            "Employees receive 24 annual leaves.",
            "Employees receive 12 sick leaves.",
            "PostgreSQL is a relational database."
        ]

        embeddings = (
            await embedding_service.embed_documents(
                documents
            )
        )

        query_embedding = (
            await embedding_service.embed_query(
                "How many vacation days do I get?"
            )
        )

        print("Number of embeddings:", len(embeddings))
        print("Dimensions:", len(embeddings[0]))

        print(
            "Vector magnitude:",
            np.linalg.norm(embeddings[0])
        )

        print(
            "First 10 values:",
            embeddings[0][:10]
        )

        print(
            "Query dimensions:",
            len(query_embedding)
        )

    finally:
        await embedding_service.close()


if __name__ == "__main__":
    asyncio.run(main())