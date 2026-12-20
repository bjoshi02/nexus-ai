from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from backend.app.agents.models import (
    ToolCall,
    ToolResult,
)


class AgentStatus(str, Enum):
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    REJECTED = "rejected"
    COMPLETED = "completed"
    MAX_ITERATIONS = "max_iterations"
    MAX_TOOL_CALLS = "max_tool_calls"
    INVALID_RESPONSE = "invalid_response"
    FAILED = "failed"


class AgentConfig(BaseModel):
    max_iterations: int = Field(
        default=8, ge=1, le=50
    )

    max_tool_calls: int = Field(
        default=15, ge=1, le=100
    )

    max_correction_retries: int = Field(
        default=2, ge=0, le=10
    )

    max_consecutive_correction_retries: int = Field(
        default=2, ge=0, le=10
    )

    temperature: float = Field(
        default=0.0, ge=0.0, le=2.0
    )

    enable_parallel_tools: bool = False

    max_parallel_tools: int = Field(
        default=3,
        ge=1,
        le=10,
    )


class AgentReliabilityMetrics(BaseModel):
    simulated_tool_call_failures: int = 0

    invalid_final_answer_failures: int = 0

    tool_execution_contract_failures: int = 0

    first_pass_tool_contract_valid: bool | None = None

    final_tool_contract_valid: bool | None = None

    tool_call_correction_retries: int = 0

    final_answer_correction_retries: int = 0

    peak_consecutive_retries: int = 0

    final_answer_attempts: int = 0

    first_pass_citation_valid: bool | None = None

    final_citation_valid: bool | None = None

    retry_exhaustion_reason: str | None = None


class ToolExecutionTrace(BaseModel):
    iteration: int

    tool_call: ToolCall

    tool_result: ToolResult

    duration_ms: float


class AgentState(BaseModel):
    question: str

    conversation_history: list[dict[str, str]] = Field(
        default_factory=list
    )

    messages: list[dict[str, Any]] = Field(
        default_factory=list
    )

    status: AgentStatus = AgentStatus.RUNNING

    iterations: int = 0

    total_tool_calls: int = 0

    correction_retries: int = 0

    reliability: AgentReliabilityMetrics = Field(
        default_factory=AgentReliabilityMetrics
    )

    traces: list[ToolExecutionTrace] = Field(
        default_factory=list
    )

    final_answer: str | None = None

    error: str | None = None

    llm_duration_ms: float = 0.0

    tool_wall_duration_ms: float = 0.0


class AgentResult(BaseModel):
    question: str

    answer: str | None = None

    status: AgentStatus

    iterations: int

    total_tool_calls: int

    correction_retries: int = 0

    reliability: AgentReliabilityMetrics = Field(
        default_factory=AgentReliabilityMetrics
    )

    traces: list[ToolExecutionTrace] = Field(
        default_factory=list
    )

    duration_ms: float

    llm_duration_ms: float

    tool_duration_ms: float

    tool_wall_duration_ms: float = 0.0

    error: str | None = None

    @property
    def success(self) -> bool:
        return self.status == AgentStatus.COMPLETED