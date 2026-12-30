import asyncio
import os
from uuid import uuid4

import pytest
from psycopg.errors import CheckViolation

from backend.app.core.config import settings
from backend.app.database.connection import Database
from backend.app.models.document import DocumentChunk, VectorRecord
from backend.app.repositories.pgvector_store import PgVectorStore
from backend.app.services.embedding_backfill_service import (
    EmbeddingBackfillService,
    MODEL_PARTITIONS,
)


def require_local_database():
    if os.getenv("NEXUSAI_RUN_POSTGRES_INTEGRATION") != "1":
        pytest.skip("Set NEXUSAI_RUN_POSTGRES_INTEGRATION=1 to enable")

    host = settings.POSTGRES_HOST.lower()
    if host not in {"localhost", "127.0.0.1", "::1"}:
        pytest.skip("Integration tests require a local PostgreSQL host")

    if settings.POSTGRES_DB != "nexusai":
        pytest.skip("Integration tests require the local nexusai database")

    if settings.EMBEDDING_MODEL not in {
        "nomic-embed-text",
        "text-embedding-3-small",
        "gemini-embedding-001",
    }:
        pytest.skip("Configured embedding model has no known partition")


def make_record(chunk_id, document_id, content, vector_index):
    embedding = [0.0] * settings.EMBEDDING_DIMENSION
    embedding[vector_index] = 1.0

    chunk = DocumentChunk(
        id=str(chunk_id),
        document_id=str(document_id),
        content=content,
        source="integration-test.txt",
        chunk_index=0,
    )
    return VectorRecord(chunk=chunk, embedding=embedding)


async def open_database():
    require_local_database()
    database = Database()
    await database.pool.open(wait=True)
    return database


async def cleanup_chunks(database, chunk_ids):
    if not chunk_ids:
        return

    async with database.pool.connection() as conn:
        async with conn.cursor() as cursor:
            await cursor.execute(
                """
                DELETE FROM document_chunks
                WHERE id = ANY(%s::uuid[])
                """,
                (chunk_ids,),
            )


@pytest.mark.asyncio
async def test_concurrent_ingestion_keeps_canonical_and_model_embeddings_consistent():
    database = await open_database()
    chunk_id = uuid4()
    document_id = uuid4()

    try:
        store = PgVectorStore(database)

        first = make_record(
            chunk_id,
            document_id,
            "Concurrent writer A",
            0,
        )
        second = make_record(
            chunk_id,
            document_id,
            "Concurrent writer B",
            1,
        )

        await asyncio.gather(
            store.add([first]),
            store.add([second]),
        )

        async with database.pool.connection() as conn:
            async with conn.cursor() as cursor:
                await cursor.execute(
                    """
                    SELECT
                        dc.content,
                        dc.embedding <=> dce.embedding AS distance
                    FROM document_chunks dc
                    JOIN document_chunk_embeddings dce
                      ON dce.chunk_id = dc.id
                    WHERE dc.id = %s
                      AND dce.embedding_model = %s
                    """,
                    (str(chunk_id), settings.EMBEDDING_MODEL),
                )
                result = await cursor.fetchone()

        assert result is not None
        assert result[0] in {
            "Concurrent writer A",
            "Concurrent writer B",
        }
        assert result[1] == pytest.approx(0.0, abs=1e-6)

    finally:
        await cleanup_chunks(database, [str(chunk_id)])
        await database.close()


@pytest.mark.asyncio
async def test_backfill_does_not_persist_embedding_for_changed_content():
    database = await open_database()
    chunk_id = uuid4()
    document_id = uuid4()

    target_model = next(
        model
        for model in MODEL_PARTITIONS
        if model != settings.EMBEDDING_MODEL
    )

    try:
        store = PgVectorStore(database)

        await store.add([
            make_record(
                chunk_id,
                document_id,
                "Updated canonical content",
                0,
            )
        ])

        service = EmbeddingBackfillService(database)

        inserted, skipped = await service._persist_batch(
            model=target_model,
            rows=[{
                "id": chunk_id,
                "content": "Old content used to generate this embedding",
            }],
            embeddings=[
                [1.0] + [0.0] * (
                    settings.EMBEDDING_DIMENSION - 1
                )
            ],
        )

        assert inserted == 0
        assert skipped == 1

        async with database.pool.connection() as conn:
            async with conn.cursor() as cursor:
                await cursor.execute(
                    """
                    SELECT COUNT(*)
                    FROM document_chunk_embeddings
                    WHERE chunk_id = %s
                      AND embedding_model = %s
                    """,
                    (str(chunk_id), target_model),
                )
                count = (await cursor.fetchone())[0]

        assert count == 0

    finally:
        await cleanup_chunks(database, [str(chunk_id)])
        await database.close()


@pytest.mark.asyncio
async def test_embedding_partition_failure_rolls_back_chunk_write(monkeypatch):
    database = await open_database()
    chunk_id = uuid4()
    document_id = uuid4()

    try:
        store = PgVectorStore(database)

        # Deliberately select a model without a corresponding partition.
        monkeypatch.setattr(
            settings,
            "EMBEDDING_MODEL",
            "integration-test-invalid-model",
        )

        with pytest.raises(CheckViolation):
            await store.add([
                make_record(
                    chunk_id,
                    document_id,
                    "This write must roll back",
                    0,
                )
            ])

        async with database.pool.connection() as conn:
            async with conn.cursor() as cursor:
                await cursor.execute(
                    """
                    SELECT COUNT(*)
                    FROM document_chunks
                    WHERE id = %s
                    """,
                    (str(chunk_id),),
                )
                count = (await cursor.fetchone())[0]

        assert count == 0

    finally:
        await cleanup_chunks(database, [str(chunk_id)])
        await database.close()
