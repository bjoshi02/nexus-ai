import hashlib

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest

from backend.app.database.migrations import (
    LEGACY_SCHEMA_CHECK_SQL,
    LEGACY_SCHEMA_VERSION,
    MigrationRunner,
)


def create_runner(tmp_path):
    return MigrationRunner(
        db=object(),
        migrations_dir=tmp_path,
    )


def test_discovers_migrations_in_numeric_order(tmp_path):
    (tmp_path / "009_latest.sql").write_text("SELECT 9;")
    (tmp_path / "002_middle.sql").write_text("SELECT 2;")
    (tmp_path / "006_earlier.sql").write_text("SELECT 6;")

    migrations = create_runner(tmp_path).discover_migrations()

    assert [item.version for item in migrations] == [2, 6, 9]
    assert [item.filename for item in migrations] == [
        "002_middle.sql",
        "006_earlier.sql",
        "009_latest.sql",
    ]


def test_calculates_sha256_checksum(tmp_path):
    sql = "SELECT 1;"
    (tmp_path / "001_initial.sql").write_text(sql)

    migrations = create_runner(tmp_path).discover_migrations()

    assert migrations[0].checksum == hashlib.sha256(
        sql.encode("utf-8")
    ).hexdigest()


def test_rejects_invalid_migration_filename(tmp_path):
    (tmp_path / "initial.sql").write_text("SELECT 1;")

    with pytest.raises(ValueError, match="Invalid migration filename"):
        create_runner(tmp_path).discover_migrations()


def test_rejects_duplicate_migration_versions(tmp_path):
    (tmp_path / "001_initial.sql").write_text("SELECT 1;")
    (tmp_path / "001_second.sql").write_text("SELECT 2;")

    with pytest.raises(ValueError, match="Duplicate migration version"):
        create_runner(tmp_path).discover_migrations()


def test_rejects_empty_migration(tmp_path):
    (tmp_path / "001_initial.sql").write_text("   \n")

    with pytest.raises(ValueError, match="Migration is empty"):
        create_runner(tmp_path).discover_migrations()


def test_rejects_missing_migration_directory_contents(tmp_path):
    with pytest.raises(RuntimeError, match="No SQL migrations found"):
        create_runner(tmp_path).discover_migrations()


class FakeCursor:
    def __init__(self, rows=None, row=None):
        self.rows = rows or []
        self.row = row

    async def fetchall(self):
        return self.rows

    async def fetchone(self):
        return self.row


class FakeConnection:
    def __init__(self, legacy_schema_complete=True):
        self.legacy_schema_complete = legacy_schema_complete
        self.executed = []

    @asynccontextmanager
    async def transaction(self):
        yield

    async def execute(self, sql, params=None, **kwargs):
        self.executed.append((sql, params, kwargs))

        normalized_sql = " ".join(sql.split())

        if normalized_sql.startswith(
            "SELECT version, filename, checksum"
        ):
            return FakeCursor(rows=[])

        if sql == LEGACY_SCHEMA_CHECK_SQL:
            return FakeCursor(row=(self.legacy_schema_complete,))

        return FakeCursor()


class FakePool:
    def __init__(self, connection):
        self._connection = connection

    @asynccontextmanager
    async def connection(self):
        yield self._connection


class FakeDatabase:
    def __init__(self, connection):
        self.pool = FakePool(connection)


@pytest.mark.asyncio
async def test_legacy_adoption_does_not_register_future_migrations(
    tmp_path,
):
    (tmp_path / "001_initial.sql").write_text("SELECT 1;")
    (tmp_path / "009_temporal.sql").write_text("SELECT 9;")
    (tmp_path / "010_embeddings.sql").write_text("SELECT 10;")

    connection = FakeConnection(legacy_schema_complete=True)
    runner = MigrationRunner(
        db=FakeDatabase(connection),
        migrations_dir=tmp_path,
    )

    await runner.run()

    adoption_inserts = [
        params
        for sql, params, _ in connection.executed
        if "ON CONFLICT (version) DO NOTHING" in sql
    ]

    assert [params[0] for params in adoption_inserts] == [1, 9]

    executed_migration_sql = [
        sql.strip()
        for sql, _, kwargs in connection.executed
        if kwargs.get("prepare") is False
    ]

    assert executed_migration_sql == ["SELECT 10;"]


@pytest.mark.asyncio
async def test_legacy_adoption_registers_only_versions_through_baseline(
    tmp_path,
):
    migrations = []

    for version in (1, 2, 6, 7, 8, 9, 10, 11):
        path = tmp_path / f"{version:03d}_migration.sql"
        path.write_text(f"SELECT {version};")

    runner = create_runner(tmp_path)
    migrations = runner.discover_migrations()

    connection = FakeConnection()

    adopted = await runner._adopt_legacy_schema(
        connection,
        migrations,
    )

    assert [item.version for item in adopted] == [
        1, 2, 6, 7, 8, 9
    ]

    assert all(
        item.version <= LEGACY_SCHEMA_VERSION
        for item in adopted
    )

    assert len(connection.executed) == 6


@pytest.mark.asyncio
async def test_incomplete_legacy_schema_does_not_trigger_adoption(
    tmp_path,
):
    (tmp_path / "001_initial.sql").write_text("SELECT 1;")

    connection = FakeConnection(legacy_schema_complete=False)
    runner = MigrationRunner(
        db=FakeDatabase(connection),
        migrations_dir=tmp_path,
    )

    await runner.run()

    adoption_inserts = [
        sql
        for sql, _, _ in connection.executed
        if "ON CONFLICT (version) DO NOTHING" in sql
    ]

    executed_migration_sql = [
        sql.strip()
        for sql, _, kwargs in connection.executed
        if kwargs.get("prepare") is False
    ]

    assert adoption_inserts == []
    assert executed_migration_sql == ["SELECT 1;"]
