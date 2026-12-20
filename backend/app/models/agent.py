from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
)

from backend.app.agents.approval import (
    ApprovalAction,
    ApprovalRequest,
)

from backend.app.agents.state import (
    AgentReliabilityMetrics,
    AgentStatus,
)


class AgentQueryRequest(BaseModel):

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    question: str = Field(
        min_length=1,
        max_length=5000,
    )

    session_id: UUID | None = None


class AgentApprovalRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    thread_id: UUID

    session_id: UUID

    approval_id: str = Field(
        min_length=64,
        max_length=64,
    )

    approval_token: SecretStr = Field(
        min_length=32,
        max_length=128,
    )

    action: ApprovalAction

    reason: str | None = Field(
        default=None,
        max_length=1000,
    )


class AgentSourceReference(BaseModel):

    citation_id: str

    file_id: str | None = None

    chunk_id: str

    source: str

    page_number: int | None = None

    content: str


class AgentToolTrace(BaseModel):

    iteration: int

    tool_name: str

    success: bool

    duration_ms: float


class AgentMemoryMetrics(BaseModel):

    history_tokens: int = Field(
        default=0,
        ge=0,
    )

    retained_turns: int = Field(
        default=0,
        ge=0,
    )

    excluded_turns: int = Field(
        default=0,
        ge=0,
    )

    persisted: bool = False


class AgentQueryResponse(BaseModel):

    question: str

    answer: str | None = None

    status: AgentStatus

    sources: list[AgentSourceReference] = Field(
        default_factory=list
    )

    traces: list[AgentToolTrace] = Field(
        default_factory=list
    )

    iterations: int

    total_tool_calls: int

    correction_retries: int

    reliability: AgentReliabilityMetrics = Field(
        default_factory=AgentReliabilityMetrics
    )

    duration_ms: float

    llm_duration_ms: float

    tool_duration_ms: float

    model: str

    provider: str

    citation_valid: bool | None = None

    error: str | None = None

    session_id: UUID | None = None

    session_version: int | None = None

    memory: AgentMemoryMetrics | None = None

    thread_id: str | None = None

    approval_request: ApprovalRequest | None = None

    approval_token: str | None = None