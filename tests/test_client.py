"""Unit tests for ResilientApiClient using httpx.MockTransport."""

from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import httpx
import pytest
from pydantic import ValidationError

from fde_00_3.client import (
    ApiClientConfig,
    ApiError,
    AuthError,
    RateLimitError,
    ResilientApiClient,
)


def make_config(
    max_retries: int = 2,
    base_backoff_seconds: float = 0.1,
    max_retry_delay_seconds: float = 30.0,
) -> ApiClientConfig:
    return ApiClientConfig(
        base_url="https://api.example.com/v1",
        api_token="test-token-123",
        timeout_seconds=5.0,
        max_retries=max_retries,
        base_backoff_seconds=base_backoff_seconds,
        max_retry_delay_seconds=max_retry_delay_seconds,
    )


def test_get_json_success_sends_bearer_header() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer test-token-123"
        assert request.url.path == "/v1/tickets"
        return httpx.Response(200, json={"tickets": [{"id": "T-101"}]})

    transport = httpx.MockTransport(handler)
    with ResilientApiClient(make_config(), transport=transport) as client:
        data = client.get_json("/tickets")
        assert data == {"tickets": [{"id": "T-101"}]}


def test_invalid_base_url_rejected() -> None:
    with pytest.raises(ValidationError):
        ApiClientConfig(base_url="not-a-valid-url", api_token="test-token-123")


def test_auth_error_401_fails_immediately_without_retries() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, json={"error": "invalid_token"})

    transport = httpx.MockTransport(handler)
    with ResilientApiClient(make_config(max_retries=3), transport=transport) as client:
        with pytest.raises(AuthError) as exc_info:
            client.get_json("/tickets")
        assert exc_info.value.status_code == 401
        assert calls == 1


def test_auth_error_403_fails_immediately_without_retries() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(403, json={"error": "forbidden"})

    transport = httpx.MockTransport(handler)
    with ResilientApiClient(make_config(max_retries=3), transport=transport) as client:
        with pytest.raises(AuthError) as exc_info:
            client.get_json("/admin/tickets")
        assert exc_info.value.status_code == 403
        assert calls == 1


def test_client_400_fails_immediately_without_retries() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, json={"error": "bad_request"})

    transport = httpx.MockTransport(handler)
    with ResilientApiClient(make_config(max_retries=3), transport=transport) as client:
        with pytest.raises(ApiError) as exc_info:
            client.get_json("/tickets")
        assert exc_info.value.status_code == 400
        assert calls == 1


def test_rate_limit_429_respects_numeric_retry_after_and_recovers() -> None:
    calls = 0
    sleep_delays: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "2"})
        return httpx.Response(200, json={"status": "ok"})

    transport = httpx.MockTransport(handler)
    with ResilientApiClient(
        make_config(max_retries=2),
        transport=transport,
        sleep_fn=sleep_delays.append,
    ) as client:
        data = client.get_json("/status")
        assert data == {"status": "ok"}
        assert calls == 2
        assert sleep_delays == [2.0]


def test_rate_limit_429_supports_http_date_retry_after() -> None:
    calls = 0
    sleep_delays: list[float] = []
    future_dt = datetime.now(timezone.utc) + timedelta(seconds=3)
    http_date = format_datetime(future_dt, usegmt=True)

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": http_date})
        return httpx.Response(200, json={"status": "ok"})

    transport = httpx.MockTransport(handler)
    with ResilientApiClient(
        make_config(max_retries=1),
        transport=transport,
        sleep_fn=sleep_delays.append,
    ) as client:
        assert client.get_json("/status") == {"status": "ok"}
        assert len(sleep_delays) == 1
        assert 1.5 <= sleep_delays[0] <= 3.5


def test_malformed_retry_after_falls_back_to_exponential_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    sleep_delays: list[float] = []
    monkeypatch.setattr("fde_00_3.client.random.uniform", lambda _a, _b: 0.25)

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "not-a-date-or-number"})
        return httpx.Response(200, json={"status": "ok"})

    transport = httpx.MockTransport(handler)
    with ResilientApiClient(
        make_config(max_retries=1, base_backoff_seconds=0.5),
        transport=transport,
        sleep_fn=sleep_delays.append,
    ) as client:
        assert client.get_json("/status") == {"status": "ok"}
        assert calls == 2
        # Attempt 0: base * (2 ** 0) + jitter = 0.5 * 1 + 0.25 = 0.75
        assert sleep_delays == pytest.approx([0.75])


def test_retry_after_is_capped_by_max_retry_delay_seconds() -> None:
    calls = 0
    sleep_delays: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "3600"})
        return httpx.Response(200, json={"status": "capped"})

    transport = httpx.MockTransport(handler)
    with ResilientApiClient(
        make_config(max_retries=1, max_retry_delay_seconds=5.0),
        transport=transport,
        sleep_fn=sleep_delays.append,
    ) as client:
        assert client.get_json("/status") == {"status": "capped"}
        assert sleep_delays == [5.0]


def test_rate_limit_429_exhausts_all_attempts_and_raises() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429)

    transport = httpx.MockTransport(handler)
    with ResilientApiClient(
        make_config(max_retries=2),
        transport=transport,
        sleep_fn=lambda _: None,
    ) as client:
        with pytest.raises(RateLimitError):
            client.get_json("/status")
        assert calls == 3


def test_server_503_retries_and_recovers() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls < 3:
            return httpx.Response(503)
        return httpx.Response(200, json={"recovered": True})

    transport = httpx.MockTransport(handler)
    with ResilientApiClient(
        make_config(max_retries=3),
        transport=transport,
        sleep_fn=lambda _: None,
    ) as client:
        assert client.get_json("/health") == {"recovered": True}
        assert calls == 3


def test_timeout_retries_then_raises_api_error() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timed out", request=request)

    transport = httpx.MockTransport(handler)
    with ResilientApiClient(
        make_config(max_retries=1),
        transport=transport,
        sleep_fn=lambda _: None,
    ) as client:
        with pytest.raises(ApiError):
            client.get_json("/slow")
        assert calls == 2


def test_config_from_env() -> None:
    cfg = ApiClientConfig.from_env(
        {
            "API_BASE_URL": "https://staging.example.com/v2",
            "API_TOKEN": "test-token-123",
            "API_TIMEOUT_SECONDS": "15.0",
            "MAX_RETRIES": "4",
            "BASE_BACKOFF_SECONDS": "0.25",
            "MAX_RETRY_DELAY_SECONDS": "12.0",
        }
    )
    assert str(cfg.base_url).rstrip("/") == "https://staging.example.com/v2"
    assert cfg.api_token == "test-token-123"
    assert cfg.timeout_seconds == 15.0
    assert cfg.max_retries == 4
    assert cfg.base_backoff_seconds == 0.25
    assert cfg.max_retry_delay_seconds == 12.0
