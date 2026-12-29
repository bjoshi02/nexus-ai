import json
import logging

import httpx
import pytest
from prometheus_client import generate_latest

from backend.app.core.observability import (
    HTTP_REQUESTS_TOTAL,
    METRICS_REGISTRY,
    JSONLogFormatter,
    record_http_request,
    request_id_context,
)
from backend.app.main import app


def test_json_log_formatter_includes_request_context():
    token = request_id_context.set("test-request-123")

    try:
        record = logging.LogRecord(
            name="nexusai.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=10,
            msg="Test event",
            args=(),
            exc_info=None,
        )

        formatted = JSONLogFormatter().format(record)
        payload = json.loads(formatted)

        assert payload["level"] == "INFO"
        assert payload["logger"] == "nexusai.test"
        assert payload["message"] == "Test event"
        assert payload["request_id"] == "test-request-123"
        assert "timestamp" in payload
    finally:
        request_id_context.reset(token)


def test_json_log_formatter_includes_request_metadata():
    record = logging.LogRecord(
        name="nexusai.http",
        level=logging.INFO,
        pathname=__file__,
        lineno=20,
        msg="HTTP request completed",
        args=(),
        exc_info=None,
    )

    record.request_id = "request-456"
    record.method = "GET"
    record.path = "/health"
    record.status_code = 200
    record.duration_ms = 12.5

    payload = json.loads(
        JSONLogFormatter().format(record)
    )

    assert payload["request_id"] == "request-456"
    assert payload["method"] == "GET"
    assert payload["path"] == "/health"
    assert payload["status_code"] == 200
    assert payload["duration_ms"] == 12.5


@pytest.mark.asyncio
async def test_http_request_logs_completion_with_request_id(caplog):
    caplog.set_level(
        logging.INFO,
        logger="nexusai.http",
    )

    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200

    request_id = response.headers["X-Request-ID"]

    completion_logs = [
        record
        for record in caplog.records
        if record.name == "nexusai.http"
        and record.getMessage() == "HTTP request completed"
    ]

    assert completion_logs

    record = completion_logs[-1]

    assert record.request_id == request_id
    assert record.method == "GET"
    assert record.path == "/health"
    assert record.status_code == 200
    assert record.duration_ms >= 0


@pytest.mark.asyncio
async def test_request_context_is_reset_after_request():
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert request_id_context.get() is None


def test_record_http_request_updates_prometheus_metrics():
    test_route = "/__metrics_test__"

    record_http_request(
        method="POST",
        route=test_route,
        status_code=201,
        duration_seconds=0.125,
    )

    metrics_output = generate_latest(
        METRICS_REGISTRY
    ).decode("utf-8")

    assert (
        'nexusai_http_requests_total'
        '{method="POST",route="/__metrics_test__",status_code="201"} 1.0'
        in metrics_output
    )

    assert (
        'nexusai_http_request_duration_seconds_count'
        '{method="POST",route="/__metrics_test__"} 1.0'
        in metrics_output
    )


@pytest.mark.asyncio
async def test_metrics_endpoint_exposes_prometheus_metrics():
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/metrics")

    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]
    assert "nexusai_http_requests_total" in response.text
    assert "nexusai_http_request_duration_seconds" in response.text


@pytest.mark.asyncio
async def test_http_middleware_records_request_metrics():
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200

    metrics_output = generate_latest(
        METRICS_REGISTRY
    ).decode("utf-8")

    assert (
        'nexusai_http_requests_total'
        '{method="GET",route="/health",status_code="200"}'
        in metrics_output
    )

    assert (
        'nexusai_http_request_duration_seconds_count'
        '{method="GET",route="/health"}'
        in metrics_output
    )
