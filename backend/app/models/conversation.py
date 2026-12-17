from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class Conversation(BaseModel):

    id: UUID

    version: int = Field(ge=0)

    created_at: datetime

    updated_at: datetime


class ConversationMessage(BaseModel):

    id: int

    conversation_id: UUID

    turn_number: int = Field(gt=0)

    role: Literal["user", "assistant"]

    content: str = Field(min_length=1)

    created_at: datetime

    def to_message(self) -> dict[str, str]:

        return {
            "role": self.role,
            "content": self.content,
        }


class ConversationSnapshot(BaseModel):

    conversation: Conversation

    messages: list[ConversationMessage] = Field(
        default_factory=list
    )


class ConversationNotFoundError(Exception):
    pass


class ConversationConflictError(Exception):
    pass