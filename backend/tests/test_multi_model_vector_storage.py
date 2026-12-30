from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.app.core.config import settings
from backend.app.models.document import (
    DocumentChunk,
    DocumentMetadata,
    VectorRecord,
)
from backend.app.repositories.pgvector_store import PgVectorStore


def make_record(content="Annual leave policy",chunk_id="chunk-1",):
    chunk = DocumentChunk(
        id=chunk_id,
        document_id="document-1",
        content=content,
        source="policy.txt",
        chunk_index=0,
    )
    embedding = [1.0] + [0.0] * (
        settings.EMBEDDING_DIMENSION - 1
    )
    return VectorRecord(chunk=chunk, embedding=embedding)


def make_metadata():
    return DocumentMetadata(
        id="file-1",
        filename="policy.txt",
        content_hash="a" * 64,
        file_type=".txt",
        file_size=100,
        chunk_count=1,
    )


def make_database():
    cursor = MagicMock()
    cursor.execute = AsyncMock()
    cursor.executemany = AsyncMock()
    cursor.fetchone = AsyncMock(return_value=("file-1",))

    connection = MagicMock()
    connection.cursor.return_value.__aenter__.return_value = cursor

    pool = MagicMock()
    pool.connection.return_value.__aenter__.return_value = connection

    database = MagicMock()
    database.pool = pool

    return database, cursor


@pytest.mark.asyncio
async def test_add_writes_legacy_and_model_specific_embeddings():
    database, cursor = make_database()
    store = PgVectorStore(database)

    await store.add([make_record()])

    assert cursor.executemany.await_count == 3

    calls = cursor.executemany.await_args_list

    invalidation_sql, invalidation_values = calls[0].args
    legacy_sql, legacy_values = calls[1].args
    embedding_sql, embedding_values = calls[2].args

    assert "DELETE FROM document_chunk_embeddings" in invalidation_sql
    assert "IS DISTINCT FROM %s" in invalidation_sql
    assert invalidation_values[0] == (
        "chunk-1",
        "Annual leave policy",
        settings.EMBEDDING_MODEL,
    )

    assert "INSERT INTO document_chunks" in legacy_sql
    assert "INSERT INTO document_chunk_embeddings" in embedding_sql

    assert embedding_values[0][0] == "chunk-1"
    assert embedding_values[0][1] == settings.EMBEDDING_MODEL
    assert legacy_values[0][-1] == settings.EMBEDDING_MODEL


@pytest.mark.asyncio
async def test_add_preserves_other_models_when_content_is_unchanged():
    database, cursor = make_database()
    store = PgVectorStore(database)

    await store.add([make_record("Annual leave policy")])

    invalidation_sql = cursor.executemany.await_args_list[0].args[0]

    assert "dc.content IS DISTINCT FROM %s" in invalidation_sql
    assert "dce.embedding_model <> %s" in invalidation_sql


@pytest.mark.asyncio
async def test_add_invalidates_other_models_when_content_changes():
    database, cursor = make_database()
    store = PgVectorStore(database)

    await store.add([make_record("Updated annual leave policy")])

    invalidation_sql, values = cursor.executemany.await_args_list[0].args

    assert "DELETE FROM document_chunk_embeddings" in invalidation_sql
    assert values[0][1] == "Updated annual leave policy"
    assert values[0][2] == settings.EMBEDDING_MODEL


@pytest.mark.asyncio
async def test_model_embedding_upsert_is_scoped_to_chunk_and_model():
    database, cursor = make_database()
    store = PgVectorStore(database)

    await store.add([make_record()])

    embedding_sql = cursor.executemany.await_args_list[2].args[0]

    assert "ON CONFLICT (chunk_id, embedding_model)" in embedding_sql
    assert "DO UPDATE SET" in embedding_sql


@pytest.mark.asyncio
async def test_save_document_writes_chunks_and_model_embeddings():
    database, cursor = make_database()
    store = PgVectorStore(database)

    result = await store.save_document(
        make_metadata(),
        [make_record()],
    )

    assert result is True
    assert cursor.execute.await_count == 3
    assert cursor.executemany.await_count == 2

    chunk_sql, chunk_values = cursor.executemany.await_args_list[0].args
    embedding_sql, embedding_values = cursor.executemany.await_args_list[1].args
    calls = cursor.execute.await_args_list

    assert "pg_advisory_xact_lock" in calls[0].args[0]
    assert "FOR UPDATE" in calls[1].args[0]
    assert "::uuid[]" in calls[1].args[0]
    assert "INSERT INTO documents" in calls[2].args[0]

    assert "INSERT INTO document_chunks" in chunk_sql
    assert "INSERT INTO document_chunk_embeddings" in embedding_sql
    assert chunk_values[0][1] == "file-1"
    assert embedding_values[0][0] == "chunk-1"
    assert embedding_values[0][1] == settings.EMBEDDING_MODEL


@pytest.mark.asyncio
async def test_save_document_returns_false_for_duplicate_document():
    database, cursor = make_database()
    cursor.fetchone.return_value = None
    store = PgVectorStore(database)

    result = await store.save_document(
        make_metadata(),
        [make_record()],
    )

    assert result is False
    assert cursor.execute.await_count == 3
    assert cursor.executemany.await_count == 0


@pytest.mark.asyncio
async def test_clear_truncates_all_embedding_and_document_tables():
    database, cursor = make_database()
    store = PgVectorStore(database)

    await store.clear()

    sql = cursor.execute.await_args.args[0]

    assert "document_chunk_embeddings" in sql
    assert "document_chunks" in sql
    assert "documents" in sql
    assert "TRUNCATE TABLE" in sql


@pytest.mark.asyncio
async def test_embedding_write_failure_propagates():
    database, cursor = make_database()
    cursor.executemany.side_effect = [
        None,
        None,
        RuntimeError("Embedding storage failed"),
    ]
    store = PgVectorStore(database)

    with pytest.raises(RuntimeError, match="Embedding storage failed"):
        await store.add([make_record()])

    assert cursor.executemany.await_count == 3


def test_embedding_validation_rejects_wrong_dimensions():
    database, _ = make_database()
    store = PgVectorStore(database)

    with pytest.raises(ValueError, match="Invalid embedding dimension"):
        store._validate_embedding([1.0, 0.0])


def test_embedding_validation_rejects_zero_vector():
    database, _ = make_database()
    store = PgVectorStore(database)

    embedding = [0.0] * settings.EMBEDDING_DIMENSION

    with pytest.raises(ValueError, match="zero vector"):
        store._validate_embedding(embedding)

@pytest.mark.asyncio
async def test_add_acquires_advisory_locks_in_sorted_order():
    database, cursor = make_database()
    store = PgVectorStore(database)

    await store.add([
        make_record(chunk_id="chunk-z"),
        make_record(chunk_id="chunk-a"),
    ])

    calls = cursor.execute.await_args_list

    assert len(calls) == 3

    advisory_sql, first_params = calls[0].args
    second_sql, second_params = calls[1].args
    row_lock_sql, row_lock_params = calls[2].args

    assert "pg_advisory_xact_lock" in advisory_sql
    assert "pg_advisory_xact_lock" in second_sql

    assert first_params == ("chunk-a",)
    assert second_params == ("chunk-z",)

    assert "FOR UPDATE" in row_lock_sql
    assert "ORDER BY id" in row_lock_sql
    assert row_lock_params == (["chunk-a", "chunk-z"],)


@pytest.mark.asyncio
async def test_add_locks_chunks_before_invalidation_and_upserts():
    database, cursor = make_database()
    store = PgVectorStore(database)

    events = []

    async def record_execute(*args, **kwargs):
        events.append(("execute", args[0]))

    async def record_executemany(*args, **kwargs):
        events.append(("executemany", args[0]))

    cursor.execute.side_effect = record_execute
    cursor.executemany.side_effect = record_executemany

    await store.add([make_record()])

    assert len(events) == 5

    assert "pg_advisory_xact_lock" in events[0][1]
    assert "FOR UPDATE" in events[1][1]
    assert "DELETE FROM document_chunk_embeddings" in events[2][1]
    assert "INSERT INTO document_chunks" in events[3][1]
    assert "INSERT INTO document_chunk_embeddings" in events[4][1]

    assert [event[0] for event in events] == [
        "execute",
        "execute",
        "executemany",
        "executemany",
        "executemany",
    ]

@pytest.mark.asyncio
async def test_search_uses_configured_model_and_similarity_ranking():
    database, cursor = make_database()
    cursor.fetchall = AsyncMock(return_value=[])

    store = PgVectorStore(database)

    query_embedding = [1.0] + [0.0] * (
        settings.EMBEDDING_DIMENSION - 1
    )

    results = await store.search(
        query_embedding=query_embedding,
        top_k=5,
    )

    assert results == []

    calls = cursor.execute.await_args_list
    assert len(calls) == 2

    sql, params = calls[1].args

    assert "JOIN document_chunk_embeddings dce" in sql
    assert "dce.embedding_model = %s" in sql
    assert "ORDER BY score DESC, c.id" in sql
    assert params[0] == settings.EMBEDDING_MODEL
    assert params[2] == 5


@pytest.mark.asyncio
async def test_filtered_search_uses_configured_model():
    database, cursor = make_database()
    cursor.fetchall = AsyncMock(return_value=[])

    store = PgVectorStore(database)

    query_embedding = [1.0] + [0.0] * (
        settings.EMBEDDING_DIMENSION - 1
    )

    results = await store.search(
        query_embedding=query_embedding,
        source="policy.txt",
    )

    assert results == []

    calls = cursor.execute.await_args_list
    assert len(calls) == 2

    sql, params = calls[1].args

    assert "WITH eligible AS MATERIALIZED" in sql
    assert "JOIN document_chunk_embeddings dce" in sql
    assert "dce.embedding_model = %s" in sql
    assert "ORDER BY embedding <=> %s, id" in sql
    assert params[0] == settings.EMBEDDING_MODEL
