from dataclasses import dataclass
from uuid import UUID

from backend.app.agents.agent import Agent
from backend.app.agents.memory.context_manager import (
    MemoryContext,
    MemoryContextManager,
    memory_context_manager,
)
from backend.app.agents.state import AgentResult
from backend.app.models.conversation import Conversation
from backend.app.repositories.conversation_repository import (
    ConversationRepository,
    conversation_repository,
)


@dataclass(frozen=True)
class ConversationExecution:

    conversation: Conversation

    result: AgentResult

    memory_context: MemoryContext


class ConversationService:

    def __init__(
        self,
        repository: ConversationRepository,
        context_manager: MemoryContextManager,
        max_history_turns: int = 50,
    ):

        if max_history_turns <= 0:
            raise ValueError(
                "max_history_turns must be positive"
            )

        self.repository = repository

        self.context_manager = context_manager

        self.max_history_turns = max_history_turns

    async def execute(
        self,
        agent: Agent,
        question: str,
        session_id: UUID | None = None,
    ) -> ConversationExecution:

        question = question.strip()

        if not question:
            raise ValueError(
                "Question cannot be empty"
            )

        if session_id is None:

            conversation = (
                await self.repository.create()
            )

            history = []

        else:

            snapshot = (
                await self.repository.load_snapshot(
                    conversation_id=session_id,
                    max_turns=self.max_history_turns,
                )
            )

            conversation = snapshot.conversation

            history = snapshot.messages

        memory_context = (
            self.context_manager.build(history)
        )

        result = await agent.run(
            question=question,
            history=memory_context.messages,
        )

        return ConversationExecution(
            conversation=conversation,
            result=result,
            memory_context=memory_context,
        )

    async def persist(
        self,
        execution: ConversationExecution,
        citation_valid: bool | None = None,
    ) -> Conversation | None:

        result = execution.result

        if not result.success:
            return None

        if not result.answer or not result.answer.strip():
            return None

        if citation_valid is False:
            return None

        return await self.repository.append_turn(
            conversation_id=execution.conversation.id,
            expected_version=execution.conversation.version,
            question=result.question,
            answer=result.answer,
        )


conversation_service = ConversationService(
    repository=conversation_repository,
    context_manager=memory_context_manager,
)