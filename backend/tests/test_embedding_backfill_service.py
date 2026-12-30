from contextlib import asynccontextmanager
from uuid import uuid4

import numpy as np
import pytest

from backend.app.services.embedding_backfill_service import (
    EmbeddingBackfillService,
    PROVIDER_MODELS,
)


class FakeCursor:
    def __init__(self, fetchone_results=None):
        self.executed = []
        self.fetchone_results = list(fetchone_results or [])

    async def execute(self, sql, params=None):
        self.executed.append((sql, params))

    async def fetchone(self):
        if self.fetchone_results:
            return self.fetchone_results.pop(0)
        return None


class FakeConnection:
    def __init__(self, cursor):
        self.fake_cursor = cursor

    @asynccontextmanager
    async def cursor(self, **kwargs):
        yield self.fake_cursor

    @asynccontextmanager
    async def transaction(self):
        yield


class FakePool:
    def __init__(self, connection):
        self.fake_connection = connection

    @asynccontextmanager
    async def connection(self):
        yield self.fake_connection


class FakeDatabase:
    def __init__(self, cursor):
        self.pool = FakePool(FakeConnection(cursor))


class FakeEmbeddingClient:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls = []
        self.closed = False

    async def embed_documents(self, contents):
        self.calls.append(contents)
        return [[1.0] * 768 for _ in contents]

    async def close(self):
        self.closed = True


class ControlledBackfillService(EmbeddingBackfillService):
    def __init__(self, batches, **kwargs):
        super().__init__(**kwargs)
        self.batches = list(batches)
        self.fetch_calls = []
        self.persist_calls = []

    async def _assert_schema(self, model):
        self.checked_model = model

    async def _fetch_batch(self, model, last_seen_id, batch_size):
        self.fetch_calls.append((model, last_seen_id, batch_size))
        if not self.batches:
            return []
        return self.batches.pop(0)

    async def _persist_batch(self, model, rows, embeddings):
        self.persist_calls.append((model, rows, embeddings))
        return len(rows), 0


@pytest.mark.asyncio
async def test_persist_batch_inserts_only_matching_chunks():
    chunk_id = uuid4()
    changed_chunk_id = uuid4()

    cursor = FakeCursor(
        fetchone_results=[
            {"chunk_id": chunk_id},
            None,
        ]
    )
    database = FakeDatabase(cursor)

    service = EmbeddingBackfillService(database)

    rows = [
        {"id": chunk_id, "content": "unchanged content"},
        {"id": changed_chunk_id, "content": "possibly changed"},
    ]
    embeddings = [
        [1.0] * 768,
        [0.5] * 768,
    ]

    inserted, skipped = await service._persist_batch(
        model="gemini-embedding-001",
        rows=rows,
        embeddings=embeddings,
    )

    assert inserted == 1
    assert skipped == 1
    assert len(cursor.executed) == 2

    sql, params = cursor.executed[0]

    assert "FOR UPDATE" in sql
    assert "ON CONFLICT (chunk_id, embedding_model)" in sql
    assert "DO NOTHING" in sql
    assert params[0] == chunk_id
    assert params[1] == "unchanged content"
    assert params[2] == chunk_id
    assert params[3] == "gemini-embedding-001"
    assert isinstance(params[4], np.ndarray)


@pytest.mark.asyncio
async def test_persist_batch_rejects_embedding_count_mismatch():
    service = EmbeddingBackfillService(FakeDatabase(FakeCursor()))

    with pytest.raises(RuntimeError, match="count does not match"):
        await service._persist_batch(
            model="gemini-embedding-001",
            rows=[{"id": uuid4(), "content": "text"}],
            embeddings=[],
        )


@pytest.mark.asyncio
async def test_persist_batch_rejects_invalid_embedding_dimension():
    service = EmbeddingBackfillService(FakeDatabase(FakeCursor()))

    with pytest.raises(ValueError, match="Invalid embedding dimension"):
        await service._persist_batch(
            model="gemini-embedding-001",
            rows=[{"id": uuid4(), "content": "text"}],
            embeddings=[[1.0, 2.0]],
        )


@pytest.mark.asyncio
async def test_persist_batch_rejects_non_finite_embedding():
    service = EmbeddingBackfillService(FakeDatabase(FakeCursor()))

    invalid_vector = [1.0] * 768
    invalid_vector[0] = float("nan")

    with pytest.raises(ValueError, match="invalid values"):
        await service._persist_batch(
            model="gemini-embedding-001",
            rows=[{"id": uuid4(), "content": "text"}],
            embeddings=[invalid_vector],
        )


@pytest.mark.asyncio
async def test_persist_batch_rejects_zero_vector():
    service = EmbeddingBackfillService(FakeDatabase(FakeCursor()))

    with pytest.raises(ValueError, match="zero vector"):
        await service._persist_batch(
            model="gemini-embedding-001",
            rows=[{"id": uuid4(), "content": "text"}],
            embeddings=[[0.0] * 768],
        )


@pytest.mark.asyncio
async def test_run_uses_provider_specific_model_and_closes_client():
    first_id = uuid4()
    second_id = uuid4()
    client_instances = []

    def factory(**kwargs):
        client = FakeEmbeddingClient(**kwargs)
        client_instances.append(client)
        return client

    service = ControlledBackfillService(
        batches=[
            [
                {"id": first_id, "content": "first"},
                {"id": second_id, "content": "second"},
            ],
        ],
        database=FakeDatabase(FakeCursor()),
        embedding_service_factory=factory,
    )

    stats = await service.run(
        provider="gemini",
        batch_size=2,
    )

    assert service.checked_model == "gemini-embedding-001"
    assert client_instances[0].kwargs == {
        "provider": "gemini",
        "model": "gemini-embedding-001",
        "batch_size": 2,
    }
    assert client_instances[0].calls == [["first", "second"]]
    assert client_instances[0].closed is True
    assert stats == {
        "selected": 2,
        "inserted": 2,
        "skipped_changed_or_conflict": 0,
    }


@pytest.mark.asyncio
async def test_run_uses_keyset_pagination_and_respects_limit():
    ids = [uuid4() for _ in range(3)]
    clients = []

    def factory(**kwargs):
        client = FakeEmbeddingClient(**kwargs)
        clients.append(client)
        return client

    service = ControlledBackfillService(
        batches=[
            [
                {"id": ids[0], "content": "one"},
                {"id": ids[1], "content": "two"},
            ],
            [{"id": ids[2], "content": "three"}],
        ],
        database=FakeDatabase(FakeCursor()),
        embedding_service_factory=factory,
    )

    stats = await service.run(
        provider="ollama",
        batch_size=2,
        limit=3,
    )

    assert service.fetch_calls == [
        ("nomic-embed-text", None, 2),
        ("nomic-embed-text", ids[1], 1),
    ]
    assert stats["selected"] == 3
    assert stats["inserted"] == 3
    assert len(service.persist_calls) == 2
    assert clients[0].closed is True


@pytest.mark.asyncio
async def test_dry_run_does_not_create_embedding_client():
    first_id = uuid4()
    factory_calls = []

    def factory(**kwargs):
        factory_calls.append(kwargs)
        return FakeEmbeddingClient(**kwargs)

    service = ControlledBackfillService(
        batches=[
            [{"id": first_id, "content": "dry run"}],
        ],
        database=FakeDatabase(FakeCursor()),
        embedding_service_factory=factory,
    )

    stats = await service.run(
        provider="gemini",
        batch_size=10,
        dry_run=True,
    )

    assert stats["selected"] == 1
    assert stats["inserted"] == 0
    assert factory_calls == []
    assert service.persist_calls == []


@pytest.mark.asyncio
async def test_run_rejects_unsupported_provider():
    service = ControlledBackfillService(
        batches=[],
        database=FakeDatabase(FakeCursor()),
    )

    with pytest.raises(ValueError, match="Unsupported provider"):
        await service.run(provider="unknown")


@pytest.mark.asyncio
async def test_run_rejects_non_positive_batch_size():
    service = ControlledBackfillService(
        batches=[],
        database=FakeDatabase(FakeCursor()),
    )

    with pytest.raises(ValueError, match="Batch size must be positive"):
        await service.run(provider="gemini", batch_size=0)


@pytest.mark.asyncio
async def test_run_rejects_non_positive_limit():
    service = ControlledBackfillService(
        batches=[],
        database=FakeDatabase(FakeCursor()),
    )

    with pytest.raises(ValueError, match="Limit must be positive"):
        await service.run(provider="gemini", limit=0)


def test_provider_model_mapping_covers_supported_providers():
    assert PROVIDER_MODELS == {
        "ollama": "nomic-embed-text",
        "openai": "text-embedding-3-small",
        "gemini": "gemini-embedding-001",
    }
