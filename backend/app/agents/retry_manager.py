from dataclasses import dataclass, field
from enum import Enum


class CorrectionType(str, Enum):

    SIMULATED_TOOL_CALL = "simulated_tool_call"

    INVALID_FINAL_ANSWER = "invalid_final_answer"


class RetryExhaustionReason(str, Enum):

    CUMULATIVE_LIMIT = "cumulative_limit"

    CONSECUTIVE_LIMIT = "consecutive_limit"

    ITERATION_LIMIT = "iteration_limit"


@dataclass(frozen=True)
class RetryDecision:

    allowed: bool

    reason: RetryExhaustionReason | None = None


@dataclass
class RetryManager:

    max_cumulative_retries: int

    max_consecutive_retries: int

    total_retries: int = field(
        default=0,
        init=False,
    )

    consecutive_retries: int = field(
        default=0,
        init=False,
    )

    peak_consecutive_retries: int = field(
        default=0,
        init=False,
    )

    retries_by_type: dict[CorrectionType, int] = field(
        default_factory=dict,
        init=False,
    )

    def __post_init__(self):

        if self.max_cumulative_retries < 0:

            raise ValueError(
                "Cumulative retry limit cannot be negative"
            )

        if self.max_consecutive_retries < 0:

            raise ValueError(
                "Consecutive retry limit cannot be negative"
            )

    def request_retry(
        self,
        correction_type: CorrectionType,
        iteration_available: bool = True,
    ) -> RetryDecision:

        if not iteration_available:

            return RetryDecision(
                allowed=False,
                reason=(
                    RetryExhaustionReason.ITERATION_LIMIT
                ),
            )

        if (
            self.total_retries
            >= self.max_cumulative_retries
        ):

            return RetryDecision(
                allowed=False,
                reason=(
                    RetryExhaustionReason.CUMULATIVE_LIMIT
                ),
            )

        if (
            self.consecutive_retries
            >= self.max_consecutive_retries
        ):

            return RetryDecision(
                allowed=False,
                reason=(
                    RetryExhaustionReason.CONSECUTIVE_LIMIT
                ),
            )

        self.total_retries += 1

        self.consecutive_retries += 1

        self.peak_consecutive_retries = max(
            self.peak_consecutive_retries,
            self.consecutive_retries,
        )

        self.retries_by_type[correction_type] = (
            self.retries_by_type.get(
                correction_type,
                0,
            ) + 1
        )

        return RetryDecision(
            allowed=True
        )

    def record_progress(self) -> None:

        self.consecutive_retries = 0

    def count(
        self,
        correction_type: CorrectionType,
    ) -> int:

        return self.retries_by_type.get(
            correction_type,
            0,
        )