from dataclasses import dataclass

from backend.app.models.conversation import (
    ConversationMessage,
)
from backend.app.rag.token_counter import (
    TokenCounter,
    token_counter,
)


@dataclass(frozen=True)
class MemoryContext:

    messages: list[dict[str, str]]

    estimated_tokens: int

    retained_turns: int

    excluded_turns: int


class MemoryContextManager:

    MESSAGE_OVERHEAD_TOKENS = 4

    def __init__(
        self,
        max_tokens: int = 2048,
        counter: TokenCounter | None = None,
    ):

        if max_tokens <= 0:
            raise ValueError(
                "max_tokens must be positive"
            )

        self.max_tokens = max_tokens

        self.counter = (
            counter
            if counter is not None
            else token_counter
        )

    def _count_message(
        self,
        message: ConversationMessage,
    ) -> int:

        return (
            self.counter.count(message.content)
            + self.counter.count(message.role)
            + self.MESSAGE_OVERHEAD_TOKENS
        )

    def build(
        self,
        messages: list[ConversationMessage],
    ) -> MemoryContext:

        turns: dict[
            int,
            list[ConversationMessage],
        ] = {}

        for message in messages:

            turns.setdefault(
                message.turn_number,
                [],
            ).append(message)

        selected_turns = []

        estimated_tokens = 0

        for turn_number in sorted(
            turns,
            reverse=True,
        ):

            turn_messages = turns[turn_number]

            roles = [
                message.role
                for message in turn_messages
            ]

            if (
                len(turn_messages) != 2
                or roles.count("user") != 1
                or roles.count("assistant") != 1
            ):
                break

            ordered_messages = sorted(
                turn_messages,
                key=lambda message: (
                    0 if message.role == "user" else 1
                ),
            )

            turn_tokens = sum(
                self._count_message(message)
                for message in ordered_messages
            )

            if (
                estimated_tokens + turn_tokens
                > self.max_tokens
            ):
                break

            selected_turns.append(
                ordered_messages
            )

            estimated_tokens += turn_tokens

        selected_turns.reverse()

        history = [
            message.to_message()
            for turn in selected_turns
            for message in turn
        ]

        return MemoryContext(
            messages=history,
            estimated_tokens=estimated_tokens,
            retained_turns=len(selected_turns),
            excluded_turns=(
                len(turns) - len(selected_turns)
            ),
        )


memory_context_manager = MemoryContextManager()