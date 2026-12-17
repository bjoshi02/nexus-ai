from pydantic import BaseModel, ConfigDict, Field

from backend.app.agents.state import AgentStatus


class AgentQueryRequest(BaseModel):

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    question: str = Field(
        min_length=1,
        max_length=5000,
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

    duration_ms: float

    llm_duration_ms: float

    tool_duration_ms: float

    model: str

    provider: str

    citation_valid: bool | None = None

    error: str | None = None