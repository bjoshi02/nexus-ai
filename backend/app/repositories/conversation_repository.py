from uuid import UUID, uuid4

from psycopg.rows import dict_row

from backend.app.database.connection import (
    Database,
    database,
)
from backend.app.models.conversation import (
    Conversation,
    ConversationMessage,
    ConversationSnapshot,
    ConversationNotFoundError,
    ConversationConflictError,
)


class ConversationRepository:

    def __init__(self, database: Database):

        self.database = database

    async def create(self) -> Conversation:

        conversation_id = uuid4()

        async with self.database.pool.connection() as conn:

            async with conn.cursor(
                row_factory=dict_row
            ) as cursor:

                await cursor.execute(
                    """
                    INSERT INTO conversations (id)
                    VALUES (%s)
                    RETURNING
                        id,
                        version,
                        created_at,
                        updated_at
                    """,
                    (conversation_id,),
                )

                row = await cursor.fetchone()

        return Conversation.model_validate(row)

    async def get(
        self,
        conversation_id: UUID,
    ) -> Conversation | None:

        async with self.database.pool.connection() as conn:

            async with conn.cursor(
                row_factory=dict_row
            ) as cursor:

                await cursor.execute(
                    """
                    SELECT
                        id,
                        version,
                        created_at,
                        updated_at
                    FROM conversations
                    WHERE id = %s
                    """,
                    (conversation_id,),
                )

                row = await cursor.fetchone()

        if row is None:
            return None

        return Conversation.model_validate(row)

    async def load_snapshot(
        self,
        conversation_id: UUID,
        max_turns: int = 50,
    ) -> ConversationSnapshot:

        if max_turns <= 0:
            raise ValueError(
                "max_turns must be positive"
            )

        async with self.database.pool.connection() as conn:

            async with conn.cursor(
                row_factory=dict_row
            ) as cursor:

                await cursor.execute(
                    """
                    SELECT
                        id,
                        version,
                        created_at,
                        updated_at
                    FROM conversations
                    WHERE id = %s
                    """,
                    (conversation_id,),
                )

                row = await cursor.fetchone()

                if row is None:
                    raise ConversationNotFoundError(
                        "Conversation not found"
                    )

                conversation = (
                    Conversation.model_validate(row)
                )

                await cursor.execute(
                    """
                    SELECT
                        id,
                        conversation_id,
                        turn_number,
                        role,
                        content,
                        created_at
                    FROM conversation_messages
                    WHERE conversation_id = %s
                      AND turn_number <= %s
                      AND turn_number > %s
                    ORDER BY
                        turn_number ASC,
                        CASE role
                            WHEN 'user' THEN 0
                            ELSE 1
                        END ASC
                    """,
                    (
                        conversation_id,
                        conversation.version,
                        max(
                            0,
                            conversation.version - max_turns,
                        ),
                    ),
                )

                rows = await cursor.fetchall()

        messages = [
            ConversationMessage.model_validate(row)
            for row in rows
        ]

        return ConversationSnapshot(
            conversation=conversation,
            messages=messages,
        )

    async def append_turn(
        self,
        conversation_id: UUID,
        expected_version: int,
        question: str,
        answer: str,
    ) -> Conversation:

        question = question.strip()
        answer = answer.strip()

        if not question or not answer:
            raise ValueError(
                "Question and answer cannot be empty"
            )

        if expected_version < 0:
            raise ValueError(
                "Version cannot be negative"
            )

        async with self.database.pool.connection() as conn:

            async with conn.transaction():

                async with conn.cursor(
                    row_factory=dict_row
                ) as cursor:

                    await cursor.execute(
                        """
                        UPDATE conversations
                        SET
                            version = version + 1,
                            updated_at = NOW()
                        WHERE id = %s
                          AND version = %s
                        RETURNING
                            id,
                            version,
                            created_at,
                            updated_at
                        """,
                        (
                            conversation_id,
                            expected_version,
                        ),
                    )

                    row = await cursor.fetchone()

                    if row is None:

                        await cursor.execute(
                            """
                            SELECT id
                            FROM conversations
                            WHERE id = %s
                            """,
                            (conversation_id,),
                        )

                        existing = await cursor.fetchone()

                        if existing is None:
                            raise ConversationNotFoundError(
                                "Conversation not found"
                            )

                        raise ConversationConflictError(
                            "Conversation changed during "
                            "execution. Retry the request."
                        )

                    conversation = (
                        Conversation.model_validate(row)
                    )

                    await cursor.executemany(
                        """
                        INSERT INTO conversation_messages (
                            conversation_id,
                            turn_number,
                            role,
                            content
                        )
                        VALUES (%s, %s, %s, %s)
                        """,
                        [
                            (
                                conversation_id,
                                conversation.version,
                                "user",
                                question,
                            ),
                            (
                                conversation_id,
                                conversation.version,
                                "assistant",
                                answer,
                            ),
                        ],
                    )

        return conversation

    async def delete(
        self,
        conversation_id: UUID,
    ) -> bool:

        async with self.database.pool.connection() as conn:

            async with conn.cursor() as cursor:

                await cursor.execute(
                    """
                    DELETE FROM conversations
                    WHERE id = %s
                    RETURNING id
                    """,
                    (conversation_id,),
                )

                row = await cursor.fetchone()

        return row is not None


conversation_repository = ConversationRepository(
    database=database
)