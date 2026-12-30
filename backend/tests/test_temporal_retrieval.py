from datetime import date
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.app.core.config import settings
from backend.app.models.document import (
    DocumentChunk, DocumentMetadata, VectorRecord,
)
from backend.app.rag.dense_retriever import DenseRetriever
from backend.app.rag.fts_retriever import FTSRetriever
from backend.app.rag.hybrid_retriever import HybridRetriever
from backend.app.rag.metadata_filters import MetadataFilters
from backend.app.rag.reranking_retriever import RerankingRetriever
from backend.app.rag.multi_query_retriever import MultiQueryRetriever
from backend.app.rag.decomposition_retriever import DecompositionRetriever
from backend.app.rag.query_router import RetrievalStrategy
from backend.app.rag.routing_retriever import RoutingRetriever
from backend.app.rag.vector_store import InMemoryVectorStore
from backend.app.repositories.pgvector_store import PgVectorStore


TARGET = date(2026, 6, 1)


def chunk(name, start=None, end=None):
    return DocumentChunk(
        id=name,
        document_id=name,
        source=name + ".txt",
        content="Annual leave entitlement",
        chunk_index=0,
        document_family="leave" if start else None,
        effective_from=start,
        effective_to=end,
    )


def fake_pool(rows):
    cursor = MagicMock()
    cursor.execute = AsyncMock()
    cursor.executemany = AsyncMock()
    cursor.fetchall = AsyncMock(side_effect=rows)
    conn = MagicMock()
    conn.cursor.return_value.__aenter__.return_value = cursor
    pool = MagicMock()
    pool.connection.return_value.__aenter__.return_value = conn
    return pool, cursor


@pytest.mark.asyncio
async def test_memory_filters_before_top_k():
    store = InMemoryVectorStore()
    # The wrong policy has the highest similarity.
    old = chunk("old", date(2025, 1, 1), date(2026, 1, 1))
    current = chunk("current", date(2026, 1, 1), date(2027, 1, 1))
    future = chunk("future", date(2027, 1, 1))
    ordinary = chunk("ordinary")
    await store.add([
        VectorRecord(chunk=old, embedding=[1.0, 0.0]),
        VectorRecord(chunk=current, embedding=[0.7, 0.3]),
        VectorRecord(chunk=future, embedding=[1.0, 0.0]),
        VectorRecord(chunk=ordinary, embedding=[1.0, 0.0]),
    ])
    results = await store.search(
        [1.0, 0.0], top_k=1,
        filters=MetadataFilters(effective_on=TARGET),
    )
    assert [r.chunk.id for r in results] == ["current"]
    unrestricted = await store.search([1.0, 0.0], top_k=4)
    assert len(unrestricted) == 4
    legacy = await store.search([1.0, 0.0], source="ordinary.txt")
    assert [r.chunk.id for r in legacy] == ["ordinary"]


@pytest.mark.asyncio
async def test_memory_include_non_temporal():
    store = InMemoryVectorStore()
    await store.add([VectorRecord(chunk=chunk("ordinary"), embedding=[1.0])])
    assert await store.search(
        [1.0], filters=MetadataFilters(effective_on=TARGET)
    ) == []
    assert len(await store.search(
        [1.0], filters=MetadataFilters(
            effective_on=TARGET, include_non_temporal=True
        )
    )) == 1


@pytest.mark.asyncio
async def test_dense_propagates_filters():
    embed = MagicMock()
    embed.embed_query = AsyncMock(return_value=[1.0])
    store = MagicMock()
    store.search = AsyncMock(return_value=[])
    filters = MetadataFilters(effective_on=TARGET)
    retriever = DenseRetriever(embed, store)
    await retriever.search("leave", filters=filters)
    assert store.search.await_args.kwargs["filters"] is filters
    await retriever.search("leave")
    assert "filters" not in store.search.await_args.kwargs


@pytest.mark.asyncio
async def test_hybrid_propagates_to_both_branches():
    dense = MagicMock()
    dense.search = AsyncMock(return_value=[])
    lexical = MagicMock()
    lexical.search = AsyncMock(return_value=[])
    filters = MetadataFilters(effective_on=TARGET)
    retriever = HybridRetriever(dense, lexical)
    assert await retriever.search("leave", filters=filters) == []
    assert dense.search.await_args.kwargs["filters"] is filters
    assert lexical.search.await_args.kwargs["filters"] is filters
    assert "threshold" not in lexical.search.await_args.kwargs


@pytest.mark.asyncio
async def test_reranker_propagates_filters():
    underlying = MagicMock()
    underlying.search = AsyncMock(return_value=[])
    retriever = RerankingRetriever(underlying, MagicMock())
    filters = MetadataFilters(period_start=date(2026, 1, 1),
                              period_end=date(2027, 1, 1))
    assert await retriever.search("leave", filters=filters) == []
    assert underlying.search.await_args.kwargs["filters"] is filters


@pytest.mark.asyncio
async def test_multi_query_preserves_original_filters():
    underlying = MagicMock()
    underlying.search = AsyncMock(return_value=[])
    expander = MagicMock()
    expander.rewrite = AsyncMock(return_value="leave entitlement")
    expander.expand = AsyncMock(return_value=["vacation days"])
    retriever = MultiQueryRetriever(underlying, expander)
    filters = MetadataFilters(effective_on=TARGET)
    assert await retriever.search("leave", filters=filters) == []
    assert underlying.search.await_count >= 2
    for call in underlying.search.await_args_list:
        assert call.kwargs["filters"] is filters


@pytest.mark.asyncio
async def test_decomposition_preserves_filters_on_fallback():
    underlying = MagicMock()
    underlying.search = AsyncMock(return_value=[])
    decomposer = MagicMock()
    decomposer.decompose = AsyncMock(return_value=[
        "2026 annual leave", "2026 sick leave"
    ])
    retriever = DecompositionRetriever(underlying, decomposer)
    filters = MetadataFilters(effective_on=TARGET)
    assert await retriever.search(
        "2026 annual leave and sick leave", filters=filters,
    ) == []
    assert underlying.search.await_count == 3
    for call in underlying.search.await_args_list:
        assert call.kwargs["filters"] is filters


@pytest.mark.asyncio
async def test_router_preserves_filters_on_fallback():
    router = MagicMock()
    router.route.return_value.strategy = RetrievalStrategy.SPARSE
    sparse = MagicMock()
    sparse.search = AsyncMock(return_value=[])
    fallback = MagicMock()
    fallback.search = AsyncMock(return_value=[])
    retriever = RoutingRetriever(router, {
        RetrievalStrategy.SPARSE: sparse,
        RetrievalStrategy.RERANKED: fallback,
    })
    filters = MetadataFilters(effective_on=TARGET)
    assert await retriever.search("leave", filters=filters) == []
    assert sparse.search.await_args.kwargs["filters"] is filters
    assert fallback.search.await_args.kwargs["filters"] is filters
    assert "threshold" not in sparse.search.await_args.kwargs
    assert "threshold" in fallback.search.await_args.kwargs


@pytest.mark.asyncio
async def test_pgvector_materializes_eligibility_before_limit():
    pool, cursor = fake_pool([[]])
    database = MagicMock()
    database.pool = pool
    store = PgVectorStore(database)

    embedding = [1.0] + [0.0] * (settings.EMBEDDING_DIMENSION - 1)
    filters = MetadataFilters(
        document_family="leave", effective_on=TARGET,
    )

    await store.search(embedding, top_k=2, filters=filters)

    sql, params = cursor.execute.await_args_list[-1].args

    assert "WITH eligible AS MATERIALIZED" in sql
    assert "JOIN document_chunk_embeddings dce" in sql
    assert "dce.embedding_model = %s" in sql
    assert "LEFT JOIN documents d" in sql
    assert "ON d.id = dc.file_id" in sql
    assert sql.index("d.effective_from <= %s") < sql.index("LIMIT %s")
    assert params[:4] == (
        settings.EMBEDDING_MODEL, "leave", TARGET, TARGET
    )
    assert params[-1] == 2
    assert sql.count("%s") == len(params)


@pytest.mark.asyncio
async def test_pgvector_unfiltered_ann_path():
    pool, cursor = fake_pool([[]])
    database = MagicMock()
    database.pool = pool
    store = PgVectorStore(database)

    embedding = [1.0] + [0.0] * (settings.EMBEDDING_DIMENSION - 1)

    await store.search(embedding)

    sql, params = cursor.execute.await_args_list[-1].args

    assert "WITH candidates AS MATERIALIZED" in sql
    assert "JOIN document_chunk_embeddings dce" in sql
    assert "dce.embedding_model = %s" in sql
    assert sql.index("ORDER BY dce.embedding <=> %s") < sql.index("LIMIT %s")
    assert sql.index("LIMIT %s") < sql.index("LEFT JOIN documents")
    assert params[0] == settings.EMBEDDING_MODEL
    assert sql.count("%s") == len(params)


@pytest.mark.asyncio
async def test_fts_strict_and_fallback_use_same_filters():
    pool, cursor = fake_pool([[], [{
        "id": "chunk", "file_id": "file", "document_id": "document",
        "content": "Annual leave", "source": "policy.txt",
        "page_number": 1, "chunk_index": 0, "score": 0.5,
        "document_family": "leave", "version": "2026",
        "effective_from": date(2026, 1, 1),
        "effective_to": date(2027, 1, 1),
    }]])

    filters = MetadataFilters(
        document_family="leave", effective_on=TARGET,
    )

    results = await FTSRetriever(pool).search("leave", filters=filters)

    assert cursor.execute.await_count == 2

    for call in cursor.execute.await_args_list:
        sql, params = call.args

        assert "LEFT JOIN documents d" in sql
        assert "ON d.id = dc.file_id" in sql
        assert "dc.embedding_model" not in sql
        assert sql.index("d.effective_from <= %s") < sql.index("LIMIT %s")
        assert params[1:4] == ("leave", TARGET, TARGET)
        assert sql.count("%s") == len(params)

    assert results[0].chunk.version == "2026"
    assert results[0].chunk.is_effective_on(TARGET)


@pytest.mark.asyncio
async def test_document_insert_persists_temporal_metadata():
    pool, cursor = fake_pool([])
    cursor.fetchone = AsyncMock(return_value=("file",))
    database = MagicMock()
    database.pool = pool
    store = PgVectorStore(database)
    metadata = DocumentMetadata(
        id="file", filename="policy.txt", content_hash="a" * 64,
        file_type=".txt", file_size=1, chunk_count=0,
        document_family="leave", version="2026",
        effective_from=date(2026, 1, 1), effective_to=date(2027, 1, 1),
    )
    assert await store.save_document(metadata, [])
    sql, params = cursor.execute.await_args.args
    assert "effective_from" in sql
    assert params[-4:] == (
        "leave", "2026", date(2026, 1, 1), date(2027, 1, 1)
    )
    assert sql.count("%s") == len(params)
