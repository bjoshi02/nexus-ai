from concurrent.futures import ThreadPoolExecutor

from backend.app.rag.citation_metrics import CitationMetrics


def test_initial_metrics_are_zero():
    metrics = CitationMetrics()

    assert metrics.to_dict() == {
        "validation_attempts": 0,
        "validation_failures": 0,
        "retry_attempts": 0,
        "successful_recoveries": 0,
        "final_failures": 0,
        "insufficient_evidence": 0,
    }


def test_records_successful_validation():
    metrics = CitationMetrics()

    metrics.record_validation(True)

    snapshot = metrics.snapshot()

    assert snapshot.validation_attempts == 1
    assert snapshot.validation_failures == 0


def test_records_failed_validation():
    metrics = CitationMetrics()

    metrics.record_validation(False)

    snapshot = metrics.snapshot()

    assert snapshot.validation_attempts == 1
    assert snapshot.validation_failures == 1


def test_records_retry_and_recovery():
    metrics = CitationMetrics()

    metrics.record_retry()
    metrics.record_recovery()

    snapshot = metrics.snapshot()

    assert snapshot.retry_attempts == 1
    assert snapshot.successful_recoveries == 1


def test_records_final_failure():
    metrics = CitationMetrics()

    metrics.record_final_failure()

    assert metrics.snapshot().final_failures == 1


def test_records_insufficient_evidence():
    metrics = CitationMetrics()

    metrics.record_insufficient_evidence()

    assert metrics.snapshot().insufficient_evidence == 1


def test_reset_clears_all_metrics():
    metrics = CitationMetrics()

    metrics.record_validation(False)
    metrics.record_retry()
    metrics.record_recovery()
    metrics.record_final_failure()
    metrics.record_insufficient_evidence()

    metrics.reset()

    assert all(
        value == 0
        for value in metrics.to_dict().values()
    )


def test_snapshot_is_immutable():
    metrics = CitationMetrics()
    snapshot = metrics.snapshot()

    assert snapshot.validation_attempts == 0

    try:
        snapshot.validation_attempts = 10
        assert False, "Snapshot should be immutable"
    except AttributeError:
        pass


def test_concurrent_metric_updates():
    metrics = CitationMetrics()

    workers = 20
    updates_per_worker = 100

    def update_metrics():
        for _ in range(updates_per_worker):
            metrics.record_validation(False)
            metrics.record_retry()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(
            executor.map(
                lambda _: update_metrics(),
                range(workers),
            )
        )

    snapshot = metrics.snapshot()

    expected = workers * updates_per_worker

    assert snapshot.validation_attempts == expected
    assert snapshot.validation_failures == expected
    assert snapshot.retry_attempts == expected
