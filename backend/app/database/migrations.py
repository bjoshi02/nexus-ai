import hashlib
import logging
import re

from dataclasses import dataclass
from pathlib import Path

from backend.app.database.connection import database


logger = logging.getLogger("nexusai.database.migrations")

MIGRATIONS_DIR = (
    Path(__file__).resolve().parents[3]
    / "infrastructure"
    / "postgres"
    / "migrations"
)

ADVISORY_LOCK_KEY = 2026122901

LEGACY_SCHEMA_VERSION = 9

MIGRATION_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    filename TEXT NOT NULL,
    checksum CHAR(64) NOT NULL,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
)
"""

LEGACY_SCHEMA_CHECK_SQL = """
SELECT
    to_regclass('public.documents') IS NOT NULL
    AND to_regclass('public.document_chunks') IS NOT NULL
    AND to_regclass('public.conversations') IS NOT NULL
    AND to_regclass('public.conversation_messages') IS NOT NULL
    AND to_regclass('public.agent_approval_executions') IS NOT NULL
    AND to_regclass('public.idx_chunks_file_id') IS NOT NULL
    AND to_regclass('public.idx_chunks_source') IS NOT NULL
    AND to_regclass('public.idx_document_chunks_search_vector') IS NOT NULL
    AND to_regclass('public.idx_conversations_updated_at') IS NOT NULL
    AND to_regclass('public.idx_agent_approvals_session') IS NOT NULL
    AND to_regclass('public.idx_documents_family') IS NOT NULL
    AND to_regclass('public.idx_documents_effective_dates') IS NOT NULL
    AND EXISTS (
        SELECT 1
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'document_chunks'
          AND column_name = 'file_id'
    )
    AND EXISTS (
        SELECT 1
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'document_chunks'
          AND column_name = 'search_vector'
    )
    AND (
        SELECT COUNT(*)
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'documents'
          AND column_name IN (
              'document_family',
              'version',
              'effective_from',
              'effective_to'
          )
    ) = 4
    AND EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conrelid = to_regclass('public.documents')
          AND conname = 'chk_document_validity'
    )
"""


@dataclass(frozen=True)
class Migration:
    version: int
    filename: str
    sql: str
    checksum: str


class MigrationRunner:
    def __init__(
        self,
        db=database,
        migrations_dir: Path = MIGRATIONS_DIR,
    ):
        self.db = db
        self.migrations_dir = Path(migrations_dir)

    def discover_migrations(self) -> list[Migration]:
        migrations = []
        seen_versions = set()

        for path in sorted(self.migrations_dir.glob("*.sql")):
            match = re.fullmatch(
                r"(\d+)_([a-zA-Z0-9_-]+)\.sql",
                path.name,
            )

            if not match:
                raise ValueError(
                    f"Invalid migration filename: {path.name}"
                )

            version = int(match.group(1))

            if version in seen_versions:
                raise ValueError(
                    f"Duplicate migration version: {version}"
                )

            seen_versions.add(version)

            sql = path.read_text(encoding="utf-8")

            if not sql.strip():
                raise ValueError(
                    f"Migration is empty: {path.name}"
                )

            migrations.append(
                Migration(
                    version=version,
                    filename=path.name,
                    sql=sql,
                    checksum=hashlib.sha256(
                        sql.encode("utf-8")
                    ).hexdigest(),
                )
            )

        if not migrations:
            raise RuntimeError(
                f"No SQL migrations found in {self.migrations_dir}"
            )

        return sorted(
            migrations,
            key=lambda item: item.version,
        )

    async def _is_legacy_schema_complete(self, connection) -> bool:
        cursor = await connection.execute(
            LEGACY_SCHEMA_CHECK_SQL
        )
        row = await cursor.fetchone()
        return bool(row[0])

    async def _adopt_legacy_schema(
        self,
        connection,
        migrations: list[Migration],
    ) -> list[Migration]:
        legacy_migrations = [
            migration
            for migration in migrations
            if migration.version <= LEGACY_SCHEMA_VERSION
        ]

        for migration in legacy_migrations:
            await connection.execute(
                """
                INSERT INTO schema_migrations (
                    version,
                    filename,
                    checksum
                )
                VALUES (%s, %s, %s)
                ON CONFLICT (version) DO NOTHING
                """,
                (
                    migration.version,
                    migration.filename,
                    migration.checksum,
                ),
            )

        logger.info(
            "Adopted existing database schema; registered %d "
            "legacy migrations through version %d",
            len(legacy_migrations),
            LEGACY_SCHEMA_VERSION,
        )

        return legacy_migrations

    async def run(self) -> None:
        migrations = self.discover_migrations()

        async with self.db.pool.connection() as connection:
            async with connection.transaction():
                await connection.execute(
                    "SELECT pg_advisory_xact_lock(%s)",
                    (ADVISORY_LOCK_KEY,),
                )

                await connection.execute(
                    MIGRATION_TABLE_SQL
                )

                cursor = await connection.execute(
                    """
                    SELECT version, filename, checksum
                    FROM schema_migrations
                    ORDER BY version
                    """
                )

                applied_rows = await cursor.fetchall()

                applied = {
                    row[0]: {
                        "filename": row[1],
                        "checksum": row[2].strip(),
                    }
                    for row in applied_rows
                }

                if not applied and await self._is_legacy_schema_complete(
                    connection
                ):
                    adopted = await self._adopt_legacy_schema(
                        connection,
                        migrations,
                    )

                    for migration in adopted:
                        applied[migration.version] = {
                            "filename": migration.filename,
                            "checksum": migration.checksum,
                        }

                for migration in migrations:
                    existing = applied.get(migration.version)

                    if existing:
                        if existing["filename"] != migration.filename:
                            raise RuntimeError(
                                "Migration filename changed for version "
                                f"{migration.version}"
                            )

                        if existing["checksum"] != migration.checksum:
                            raise RuntimeError(
                                "Migration checksum mismatch for version "
                                f"{migration.version}. Create a new migration "
                                "instead of modifying an applied migration."
                            )

                        continue

                    logger.info(
                        "Applying migration %03d: %s",
                        migration.version,
                        migration.filename,
                    )

                    await connection.execute(
                        migration.sql,
                        prepare=False,
                    )

                    await connection.execute(
                        """
                        INSERT INTO schema_migrations (
                            version,
                            filename,
                            checksum
                        )
                        VALUES (%s, %s, %s)
                        """,
                        (
                            migration.version,
                            migration.filename,
                            migration.checksum,
                        ),
                    )

                logger.info(
                    "Database migrations are up to date"
                )


migration_runner = MigrationRunner()
