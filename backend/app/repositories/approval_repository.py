import hashlib
import secrets

from contextlib import asynccontextmanager
from dataclasses import asdict
from uuid import UUID

from psycopg import AsyncConnection
from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from backend.app.core.config import settings

from backend.app.database.connection import (
    Database,
    database,
)

from backend.app.agents.memory.context_manager import (
    MemoryContext,
)


class ApprovalNotFoundError(Exception):
    pass


class ApprovalBusyError(Exception):
    pass


class ApprovalRepository:

    def __init__(self, database: Database):

        self.database = database

        self.conninfo = make_conninfo(
            host=settings.POSTGRES_HOST,
            port=settings.POSTGRES_PORT,
            dbname=settings.POSTGRES_DB,
            user=settings.POSTGRES_USER,
            password=settings.POSTGRES_PASSWORD,
            sslmode=settings.POSTGRES_SSLMODE,
        )

    @staticmethod
    def hash_token(token: str) -> str:

        return hashlib.sha256(
            token.encode("utf-8")
        ).hexdigest()

    async def create(
        self,
        thread_id: str,
        session_id: UUID,
        session_version: int,
        memory_context: MemoryContext,
    ) -> str:

        token = secrets.token_urlsafe(32)

        async with self.database.pool.connection() as conn:

            await conn.execute(
                """
                INSERT INTO agent_approval_executions (
                    thread_id,
                    session_id,
                    session_version,
                    approval_token_hash,
                    memory_context
                )
                VALUES (%s, %s, %s, %s, %s)
                """,
                (
                    UUID(thread_id),
                    session_id,
                    session_version,
                    self.hash_token(token),
                    Jsonb(asdict(memory_context)),
                ),
            )

        return token

    async def _get_record(
        self,
        conn,
        thread_id: UUID,
        session_id: UUID,
        token: str,
    ) -> dict:

        cursor = await conn.execute(
            """
            SELECT *
            FROM agent_approval_executions
            WHERE thread_id = %s
              AND session_id = %s
            """,
            (thread_id, session_id),
        )

        record = await cursor.fetchone()

        if record is None:
            raise ApprovalNotFoundError()

        if not secrets.compare_digest(
            record["approval_token_hash"],
            self.hash_token(token),
        ):
            raise ApprovalNotFoundError()

        return record

    @asynccontextmanager
    async def lock_execution(
        self,
        thread_id: str,
        session_id: UUID,
        token: str,
    ):

        execution_id = UUID(thread_id)

        async with await AsyncConnection.connect(
            self.conninfo,
            autocommit=True,
            row_factory=dict_row,
            connect_timeout=5,
        ) as conn:

            async with conn.transaction():

                await self._get_record(
                    conn,
                    execution_id,
                    session_id,
                    token,
                )

                cursor = await conn.execute(
                    """
                    SELECT pg_try_advisory_xact_lock(
                        hashtextextended(%s, 0)
                    ) AS acquired
                    """,
                    (f"agent-approval:{execution_id}",),
                )

                lock = await cursor.fetchone()

                if not lock["acquired"]:
                    raise ApprovalBusyError()

                record = await self._get_record(
                    conn,
                    execution_id,
                    session_id,
                    token,
                )

                yield record

    async def delete(
        self,
        thread_id: str,
    ) -> None:

        async with self.database.pool.connection() as conn:

            await conn.execute(
                """
                DELETE FROM agent_approval_executions
                WHERE thread_id = %s
                """,
                (UUID(thread_id),),
            )


approval_repository = ApprovalRepository(
    database=database
)