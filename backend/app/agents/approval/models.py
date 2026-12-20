from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from backend.app.agents.models import ToolCall


class ApprovalAction(str, Enum):

    APPROVE = "approve"
    REJECT = "reject"


class ApprovalRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    approval_id: str

    iteration: int = Field(ge=1)

    reason: str

    tool_calls: list[ToolCall] = Field(
        min_length=1
    )

    protected_tools: list[str] = Field(
        min_length=1
    )


class ApprovalDecision(BaseModel):

    model_config = ConfigDict(extra="forbid")

    approval_id: str

    action: ApprovalAction

    reason: str | None = Field(
        default=None,
        max_length=1000,
    )

    @property
    def approved(self) -> bool:

        return self.action == ApprovalAction.APPROVE