from __future__ import annotations

import numpy as np
from psycopg.rows import dict_row

from backend.app.core.config import settings
from backend.app.database.connection import Database
from backend.app.database.migrations import MigrationRunner
from backend.app.services.embedding_service import EmbeddingService


PROVIDER_MODELS = {
    "ollama": "nomic-embed-text",
    "openai": "text-embedding-3-small",
    "gemini": "gemini-embedding-001",
}

MODEL_PARTITIONS = {
    "nomic-embed-text": "document_chunk_embeddings_nomic",
    "text-embedding-3-small": "document_chunk_embeddings_openai",
    "gemini-embedding-001": "document_chunk_embeddings_gemini",
}


class EmbeddingBackfillService:
    """Backfill missing model-specific embeddings without overwriting vectors."""

    def __init__(
        self,
        database: Database,
        embedding_service_factory=EmbeddingService,
    ):
        self.database = database
        self.embedding_service_factory = embedding_service_factory

    async def _assert_schema(self, model: str) -> None:
        partition = MODEL_PARTITIONS[model]

        migrations = MigrationRunner(
            db=self.database
        ).discover_migrations()

        migration = next(
            (item for item in migrations if item.version == 10),
            None,
        )

        if migration is None:
            raise RuntimeError(
                "Migration 010 SQL file was not found"
            )

        async with self.database.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cursor:
                await cursor.execute(
                    """
                    SELECT
                        to_regclass(
                            'public.document_chunk_embeddings'
                        ) AS parent,
                        to_regclass(%s) AS target_partition,
                        to_regclass(
                            'public.schema_migrations'
                        ) AS migration_table
                    """,
                    (f"public.{partition}",),
                )
                schema = await cursor.fetchone()

                if (
                    schema["parent"] is None
                    or schema["target_partition"] is None
                    or schema["migration_table"] is None
                ):
                    raise RuntimeError(
                        "Migration 010 is not available: "
                        "the embedding table, target partition, "
                        "or migration history is missing"
                    )

                await cursor.execute(
                    """
                    SELECT filename, checksum
                    FROM schema_migrations
                    WHERE version = 10
                    """
                )
                applied = await cursor.fetchone()

        if applied is None:
            raise RuntimeError(
                "Migration 010 is not recorded as applied"
            )

        if (
            applied["filename"] != migration.filename
            or applied["checksum"].strip() != migration.checksum
        ):
            raise RuntimeError(
                "Migration 010 filename/checksum does not match "
                "the current migration file"
            )

    async def _fetch_batch(
        self,
        model: str,
        last_seen_id,
        batch_size: int,
    ) -> list[dict]:
        async with self.database.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cursor:
                await cursor.execute(
                    """
                    SELECT dc.id, dc.content
                    FROM document_chunks AS dc
                    WHERE NOT EXISTS (
                        SELECT 1
                        FROM document_chunk_embeddings AS dce
                        WHERE dce.chunk_id = dc.id
                          AND dce.embedding_model = %s
                    )
                    AND (
                        %s::uuid IS NULL
                        OR dc.id > %s::uuid
                    )
                    ORDER BY dc.id
                    LIMIT %s
                    """,
                    (
                        model,
                        last_seen_id,
                        last_seen_id,
                        batch_size,
                    ),
                )
                return await cursor.fetchall()

    async def _persist_batch(
        self,
        model: str,
        rows: list[dict],
        embeddings: list[list[float]],
    ) -> tuple[int, int]:
        if len(rows) != len(embeddings):
            raise RuntimeError(
                "Embedding count does not match selected chunk count"
            )

        inserted = 0
        skipped_changed = 0

        async with self.database.pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cursor:
                    for row, embedding in zip(rows, embeddings):
                        vector = np.asarray(embedding, dtype=np.float32)

                        if vector.shape != (settings.EMBEDDING_DIMENSION,):
                            raise ValueError(
                                f"Invalid embedding dimension for chunk {row['id']}"
                            )

                        if not np.all(np.isfinite(vector)):
                            raise ValueError(
                                f"Embedding contains invalid values for chunk {row['id']}"
                            )

                        if np.linalg.norm(vector) == 0:
                            raise ValueError(
                                f"Embedding is a zero vector for chunk {row['id']}"
                            )

                        await cursor.execute(
                            """
                            WITH current_chunk AS (
                                SELECT id
                                FROM document_chunks
                                WHERE id = %s
                                  AND content = %s
                                FOR UPDATE
                            )
                            INSERT INTO document_chunk_embeddings (
                                chunk_id,
                                embedding_model,
                                embedding
                            )
                            SELECT %s, %s, %s
                            FROM current_chunk
                            ON CONFLICT (chunk_id, embedding_model)
                            DO NOTHING
                            RETURNING chunk_id
                            """,
                            (
                                row["id"],
                                row["content"],
                                row["id"],
                                model,
                                vector,
                            ),
                        )

                        result = await cursor.fetchone()

                        if result is not None:
                            inserted += 1
                        else:
                            skipped_changed += 1

        return inserted, skipped_changed

    async def run(
        self,
        provider: str,
        batch_size: int = 32,
        limit: int | None = None,
        dry_run: bool = False,
    ) -> dict[str, int]:
        if provider not in PROVIDER_MODELS:
            raise ValueError(f"Unsupported provider: {provider}")

        if batch_size <= 0:
            raise ValueError("Batch size must be positive")

        if limit is not None and limit <= 0:
            raise ValueError("Limit must be positive")

        model = PROVIDER_MODELS[provider]

        await self._assert_schema(model)

        stats = {
            "selected": 0,
            "inserted": 0,
            "skipped_changed_or_conflict": 0,
        }

        embedding_service = None

        try:
            if not dry_run:
                embedding_service = self.embedding_service_factory(
                    provider=provider,
                    model=model,
                    batch_size=batch_size,
                )

            last_seen_id = None

            while True:
                remaining = (
                    batch_size
                    if limit is None
                    else min(batch_size, limit - stats["selected"])
                )

                if remaining <= 0:
                    break

                rows = await self._fetch_batch(
                    model=model,
                    last_seen_id=last_seen_id,
                    batch_size=remaining,
                )

                if not rows:
                    break

                last_seen_id = rows[-1]["id"]
                stats["selected"] += len(rows)

                if dry_run:
                    continue

                contents = [row["content"] for row in rows]
                embeddings = await embedding_service.embed_documents(
                    contents
                )

                inserted, skipped = await self._persist_batch(
                    model=model,
                    rows=rows,
                    embeddings=embeddings,
                )

                stats["inserted"] += inserted
                stats["skipped_changed_or_conflict"] += skipped

                print(
                    f"Selected: {stats['selected']} | "
                    f"Inserted: {stats['inserted']} | "
                    f"Skipped: {stats['skipped_changed_or_conflict']}"
                )

        finally:
            if embedding_service is not None:
                await embedding_service.close()

        return stats
