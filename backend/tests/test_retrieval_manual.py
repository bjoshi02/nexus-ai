
import asyncio

from backend.app.models.document import (
    DocumentChunk,
    VectorRecord
)

from backend.app.services.embedding_service import (
    embedding_service
)

from backend.app.rag.vector_store import (
    InMemoryVectorStore
)


async def main():

    store = InMemoryVectorStore()

    texts = [
        "Employees receive 24 annual leaves.",
        "Employees receive 12 sick leaves.",
        "Employees have health insurance of INR 10 lakh.",
        "The company provides INR 50000 for learning.",
        "PostgreSQL is a relational database."
    ]

    try:

        embeddings = (
            await embedding_service.embed_documents(
                texts
            )
        )

        records = []

        for index, (text, embedding) in enumerate(
            zip(texts, embeddings, strict=True)
        ):

            chunk = DocumentChunk(
                document_id="test-document",
                content=text,
                source="test.txt",
                chunk_index=index
            )

            records.append(
                VectorRecord(
                    chunk=chunk,
                    embedding=embedding
                )
            )

        await store.add(records)

        question = "Does the company pay for professional courses?"

        query_embedding = (
            await embedding_service.embed_query(
                question
            )
        )

        results = await store.search(
            query_embedding,
            top_k=3
        )

        print(f"Question: {question}")

        for result in results:

            print(
                f"Score: {result.score:.4f}"
            )

            print(
                f"Content: {result.chunk.content}\n"
            )

    finally:
        await embedding_service.close()


if __name__ == "__main__":
    asyncio.run(main())
