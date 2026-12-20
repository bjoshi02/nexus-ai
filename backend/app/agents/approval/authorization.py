from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Iterator

from backend.app.agents.models import ToolCall


ToolIdentity = tuple[str, str, str]


_authorized_calls: ContextVar[
    frozenset[ToolIdentity]
] = ContextVar(
    "authorized_tool_calls",
    default=frozenset(),
)


def tool_identity(
    tool_call: ToolCall,
) -> ToolIdentity:

    return (
        tool_call.id,
        tool_call.name,
        tool_call.arguments,
    )


def is_tool_authorized(
    tool_call: ToolCall,
) -> bool:

    return (
        tool_identity(tool_call)
        in _authorized_calls.get()
    )


@contextmanager
def authorize_tool_calls(
    tool_calls: list[ToolCall],
) -> Iterator[None]:

    identities = frozenset(
        tool_identity(call)
        for call in tool_calls
    )

    token = _authorized_calls.set(
        identities
    )

    try:

        yield

    finally:

        _authorized_calls.reset(token)