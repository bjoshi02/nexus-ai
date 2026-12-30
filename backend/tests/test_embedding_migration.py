from pathlib import Path

from backend.app.database.migrations import MigrationRunner


MIGRATION_PATH = (
    Path(__file__).resolve().parents[2]
    / "infrastructure"
    / "postgres"
    / "migrations"
    / "010_multi_model_embeddings.sql"
)


def test_multi_model_embedding_migration_is_discovered():
    runner = MigrationRunner(
        db=object(),
        migrations_dir=MIGRATION_PATH.parent,
    )

    migrations = runner.discover_migrations()

    migration = next(
        item for item in migrations
        if item.version == 10
    )

    assert migration.filename == "010_multi_model_embeddings.sql"


def test_embedding_table_is_partitioned_by_model():
    sql = MIGRATION_PATH.read_text(encoding="utf-8")

    assert "PARTITION BY LIST (embedding_model)" in sql

    assert "nomic-embed-text" in sql
    assert "text-embedding-3-small" in sql
    assert "gemini-embedding-001" in sql


def test_legacy_embeddings_are_backfilled():
    sql = MIGRATION_PATH.read_text(encoding="utf-8")

    assert "INSERT INTO document_chunk_embeddings" in sql
    assert "FROM document_chunks" in sql
    assert "ON CONFLICT (chunk_id, embedding_model) DO NOTHING" in sql


def test_each_embedding_model_has_an_isolated_hnsw_index():
    sql = MIGRATION_PATH.read_text(encoding="utf-8")

    assert "ON document_chunk_embeddings_nomic" in sql
    assert "ON document_chunk_embeddings_openai" in sql
    assert "ON document_chunk_embeddings_gemini" in sql

    assert sql.count("USING hnsw (embedding vector_cosine_ops)") == 3


def test_embedding_rows_cascade_when_chunks_are_deleted():
    sql = MIGRATION_PATH.read_text(encoding="utf-8")

    assert "REFERENCES document_chunks(id)" in sql
    assert "ON DELETE CASCADE" in sql


def test_legacy_embedding_columns_are_not_removed():
    sql = MIGRATION_PATH.read_text(encoding="utf-8")

    assert "ALTER TABLE document_chunks" not in sql
    assert "DROP COLUMN embedding" not in sql
    assert "DROP INDEX" not in sql
