from collections import deque
from math import ceil
from threading import Lock
from time import monotonic


class InMemoryRateLimiter:
    """Thread-safe sliding-window rate limiter for a single API process."""

    def __init__(self, max_keys: int = 10_000):
        self._requests: dict[tuple[str, str], deque[float]] = {}
        self._lock = Lock()
        self._max_keys = max_keys

    def check(
        self,
        key: tuple[str, str],
        limit: int,
        window_seconds: int,
        now: float | None = None,
    ) -> tuple[bool, int]:
        current = monotonic() if now is None else now
        cutoff = current - window_seconds

        with self._lock:
            # Remove expired entries and prevent unbounded key growth.
            expired_keys = [
                stored_key
                for stored_key, timestamps in self._requests.items()
                if not timestamps or timestamps[-1] <= cutoff
            ]
            for stored_key in expired_keys:
                del self._requests[stored_key]

            timestamps = self._requests.setdefault(key, deque())

            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()

            if len(timestamps) >= limit:
                retry_after = max(
                    1,
                    ceil(window_seconds - (current - timestamps[0])),
                )
                return False, retry_after

            timestamps.append(current)

            if len(self._requests) > self._max_keys:
                oldest_keys = sorted(
                    self._requests,
                    key=lambda stored_key: (
                        self._requests[stored_key][0]
                        if self._requests[stored_key]
                        else 0
                    ),
                )
                for stored_key in oldest_keys[
                    : len(self._requests) - self._max_keys
                ]:
                    self._requests.pop(stored_key, None)

            return True, 0

    def reset(self) -> None:
        """Clear stored request history, primarily for tests."""
        with self._lock:
            self._requests.clear()


rate_limiter = InMemoryRateLimiter()


# Limits are per client IP and per endpoint category.
RATE_LIMITS = {
    "chat": (20, 60),
    "rag_query": (20, 60),
    "agent_query": (10, 60),
    "agent_approval": (20, 60),
    "ingest": (5, 3600),
}


def classify_request(method: str, path: str) -> str | None:
    if method != "POST":
        return None

    if path == "/api/v1/chat":
        return "chat"

    if path == "/api/v1/rag/query":
        return "rag_query"

    if path == "/api/v1/agent/query":
        return "agent_query"

    if path == "/api/v1/agent/approval":
        return "agent_approval"

    if path == "/api/v1/rag/ingest":
        return "ingest"

    return None
