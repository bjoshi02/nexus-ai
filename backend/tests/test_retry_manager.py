import pytest

from backend.app.agents.retry_manager import (
    CorrectionType,
    RetryExhaustionReason,
    RetryManager,
)


SIMULATED = CorrectionType.SIMULATED_TOOL_CALL

INVALID_ANSWER = CorrectionType.INVALID_FINAL_ANSWER


def make_manager(
    cumulative=5,
    consecutive=2,
):

    return RetryManager(
        max_cumulative_retries=cumulative,
        max_consecutive_retries=consecutive,
    )


def test_initial_state():

    manager = make_manager()

    assert manager.total_retries == 0

    assert manager.consecutive_retries == 0

    assert manager.peak_consecutive_retries == 0


def test_retry_increments_counters():

    manager = make_manager()

    decision = manager.request_retry(SIMULATED)

    assert decision.allowed is True

    assert decision.reason is None

    assert manager.total_retries == 1

    assert manager.consecutive_retries == 1


def test_consecutive_limit():

    manager = make_manager()

    assert manager.request_retry(SIMULATED).allowed

    assert manager.request_retry(SIMULATED).allowed

    decision = manager.request_retry(SIMULATED)

    assert decision.allowed is False

    assert (
        decision.reason
        == RetryExhaustionReason.CONSECUTIVE_LIMIT
    )

    assert manager.total_retries == 2


def test_cumulative_limit():

    manager = make_manager(
        cumulative=2,
        consecutive=5,
    )

    assert manager.request_retry(SIMULATED).allowed

    manager.record_progress()

    assert manager.request_retry(SIMULATED).allowed

    manager.record_progress()

    decision = manager.request_retry(SIMULATED)

    assert decision.allowed is False

    assert (
        decision.reason
        == RetryExhaustionReason.CUMULATIVE_LIMIT
    )


def test_progress_resets_only_consecutive():

    manager = make_manager()

    manager.request_retry(SIMULATED)

    manager.record_progress()

    assert manager.consecutive_retries == 0

    assert manager.total_retries == 1


def test_intermittent_failures_recover():

    manager = make_manager()

    for _ in range(5):

        assert manager.request_retry(SIMULATED).allowed

        manager.record_progress()

    assert manager.total_retries == 5

    assert manager.consecutive_retries == 0

    assert manager.peak_consecutive_retries == 1


def test_retry_categories_share_budget():

    manager = make_manager()

    assert manager.request_retry(SIMULATED).allowed

    assert manager.request_retry(INVALID_ANSWER).allowed

    decision = manager.request_retry(INVALID_ANSWER)

    assert decision.allowed is False

    assert manager.total_retries == 2


def test_retry_type_counts():

    manager = make_manager()

    manager.request_retry(SIMULATED)

    manager.record_progress()

    manager.request_retry(INVALID_ANSWER)

    manager.request_retry(INVALID_ANSWER)

    assert manager.count(SIMULATED) == 1

    assert manager.count(INVALID_ANSWER) == 2

    assert manager.total_retries == 3


def test_iteration_limit():

    manager = make_manager()

    decision = manager.request_retry(
        SIMULATED,
        iteration_available=False,
    )

    assert decision.allowed is False

    assert (
        decision.reason
        == RetryExhaustionReason.ITERATION_LIMIT
    )

    assert manager.total_retries == 0


def test_zero_cumulative_budget():

    manager = make_manager(cumulative=0)

    decision = manager.request_retry(SIMULATED)

    assert decision.allowed is False

    assert manager.total_retries == 0


def test_zero_consecutive_budget():

    manager = make_manager(consecutive=0)

    decision = manager.request_retry(SIMULATED)

    assert decision.allowed is False

    assert (
        decision.reason
        == RetryExhaustionReason.CONSECUTIVE_LIMIT
    )


def test_denied_retry_does_not_increment():

    manager = make_manager(
        cumulative=1,
        consecutive=1,
    )

    manager.request_retry(SIMULATED)

    manager.request_retry(INVALID_ANSWER)

    assert manager.total_retries == 1

    assert manager.count(INVALID_ANSWER) == 0


def test_peak_consecutive_retries():

    manager = make_manager()

    manager.request_retry(SIMULATED)

    manager.request_retry(SIMULATED)

    manager.record_progress()

    manager.request_retry(INVALID_ANSWER)

    assert manager.peak_consecutive_retries == 2

    assert manager.consecutive_retries == 1


def test_manager_instances_are_isolated():

    first = make_manager()

    second = make_manager()

    first.request_retry(SIMULATED)

    assert second.total_retries == 0

    assert second.consecutive_retries == 0

    assert second.count(SIMULATED) == 0


@pytest.mark.parametrize(
    "cumulative,consecutive",
    [
        (-1, 2),
        (5, -1),
    ],
)
def test_negative_limits(
    cumulative,
    consecutive,
):

    with pytest.raises(ValueError):

        make_manager(
            cumulative=cumulative,
            consecutive=consecutive,
        )