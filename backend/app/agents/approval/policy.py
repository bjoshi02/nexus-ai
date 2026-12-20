import hashlib
import json

from backend.app.agents.approval.models import (
    ApprovalRequest,
)

from backend.app.agents.models import ToolCall

from backend.app.agents.tool_registry import (
    ToolRegistry,
)


class ApprovalPolicy:

    def __init__(
        self,
        registry: ToolRegistry,
    ):

        self.registry = registry

    def requires_approval(
        self,
        tool_name: str,
    ) -> bool:

        if tool_name not in self.registry:
            return False

        tool = self.registry.get(tool_name)

        return tool.requires_approval

    def evaluate(
        self,
        tool_calls: list[ToolCall],
        iteration: int,
        thread_id: str,
    ) -> ApprovalRequest | None:

        protected_tools = sorted({
            call.name
            for call in tool_calls
            if self.requires_approval(call.name)
        })

        if not protected_tools:
            return None

        payload = {
            "thread_id": thread_id,
            "iteration": iteration,
            "tool_calls": [
                call.model_dump(mode="json")
                for call in tool_calls
            ],
        }

        serialized = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        )

        approval_id = hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

        return ApprovalRequest(
            approval_id=approval_id,
            iteration=iteration,
            reason=(
                "Tool batch contains actions "
                "requiring human approval"
            ),
            tool_calls=tool_calls,
            protected_tools=protected_tools,
        )