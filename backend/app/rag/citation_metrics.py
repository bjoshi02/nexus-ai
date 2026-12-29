from dataclasses import asdict, dataclass
from threading import Lock


@dataclass(frozen=True)
class CitationMetricsSnapshot:
    validation_attempts: int
    validation_failures: int
    retry_attempts: int
    successful_recoveries: int
    final_failures: int
    insufficient_evidence: int


class CitationMetrics:
    """
    Thread-safe, process-local metrics for citation validation.

    Metrics are maintained independently for each RAGPipeline instance.
    """

    def __init__(self):
        self._lock = Lock()
        self._validation_attempts = 0
        self._validation_failures = 0
        self._retry_attempts = 0
        self._successful_recoveries = 0
        self._final_failures = 0
        self._insufficient_evidence = 0

    def record_validation(self, is_valid: bool) -> None:
        with self._lock:
            self._validation_attempts += 1

            if not is_valid:
                self._validation_failures += 1

    def record_retry(self) -> None:
        with self._lock:
            self._retry_attempts += 1

    def record_recovery(self) -> None:
        with self._lock:
            self._successful_recoveries += 1

    def record_final_failure(self) -> None:
        with self._lock:
            self._final_failures += 1

    def record_insufficient_evidence(self) -> None:
        with self._lock:
            self._insufficient_evidence += 1

    def snapshot(self) -> CitationMetricsSnapshot:
        with self._lock:
            return CitationMetricsSnapshot(
                validation_attempts=self._validation_attempts,
                validation_failures=self._validation_failures,
                retry_attempts=self._retry_attempts,
                successful_recoveries=self._successful_recoveries,
                final_failures=self._final_failures,
                insufficient_evidence=self._insufficient_evidence,
            )

    def reset(self) -> None:
        with self._lock:
            self._validation_attempts = 0
            self._validation_failures = 0
            self._retry_attempts = 0
            self._successful_recoveries = 0
            self._final_failures = 0
            self._insufficient_evidence = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self.snapshot())
