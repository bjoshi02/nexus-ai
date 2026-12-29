import hashlib

import pytest

from backend.app.database.migrations import MigrationRunner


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
