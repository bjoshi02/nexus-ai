"""Day 31: explicitly backfill the two verified synthetic policy records."""
import argparse
import asyncio
from datetime import date

from psycopg.rows import dict_row

from backend.app.database.connection import database


POLICIES = (
    (
        "2edf5841-f74c-4cb0-886a-594910214035",
        "employee_leave_2026.txt",
        "AST-EMPLOYEE_LEAVE_2026 | Effective: 1 January 2026",
        ("leave_policy", "2026", date(2026, 1, 1), date(2027, 1, 1)),
    ),
    (
        "c1fdf670-7f6f-47be-ab97-52c15dd6fbda",
        "employee_leave_2027.txt",
        "AST-EMPLOYEE_LEAVE_2027 | Effective: 1 January 2027",
        ("leave_policy", "2027", date(2027, 1, 1), None),
    ),
)

FIELDS = ("document_family", "version", "effective_from", "effective_to")


async def main(apply: bool) -> None:
    await database.connect()
    try:
        async with database.pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor(row_factory=dict_row) as cursor:
                    for file_id, filename, header, expected in POLICIES:
                        await cursor.execute(
                            """
                            SELECT filename, document_family, version,
                                   effective_from, effective_to
                            FROM documents
                            WHERE id = %s
                            FOR UPDATE
                            """,
                            (file_id,),
                        )
                        row = await cursor.fetchone()
                        if row is None or row["filename"] != filename:
                            raise RuntimeError(
                                f"Verified document ID/filename no longer matches: {filename}"
                            )
                        await cursor.execute(
                            """
                            SELECT content
                            FROM document_chunks
                            WHERE file_id = %s AND chunk_index = 0
                            """,
                            (file_id,),
                        )
                        first_chunks = await cursor.fetchall()
                        if len(first_chunks) != 1 or header not in first_chunks[0]["content"]:
                            raise RuntimeError(
                                f"Document header changed or could not be verified: {filename}"
                            )
                        current = tuple(row[key] for key in FIELDS)
                        if current == expected:
                            print(f"ALREADY SET: {filename} {expected}")
                            continue
                        if any(value is not None for value in current):
                            raise RuntimeError(
                                f"Conflicting existing metadata for {filename}; no changes committed"
                            )
                        print(f"{'UPDATE' if apply else 'PLAN'}: {filename} {expected}")
                        if apply:
                            await cursor.execute(
                                """
                                UPDATE documents
                                SET document_family = %s, version = %s,
                                    effective_from = %s, effective_to = %s
                                WHERE id = %s
                                """,
                                (*expected, file_id),
                            )
                            if cursor.rowcount != 1:
                                raise RuntimeError("Unexpected update count")
    finally:
        await database.close()
    print("Backfill committed." if apply else "Dry run complete. No data changed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="Commit verified updates")
    asyncio.run(main(parser.parse_args().apply))
