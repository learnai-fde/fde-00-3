"""Unit tests for ResilientApiClient using httpx.MockTransport."""

import httpx
import pytest

from fde_00_3.client import (
    ApiClientConfig,
    ApiError,
    AuthError,
    RateLimitError,
    ResilientApiClient,
)


def make_config(max_retries: int = 2) -> ApiClientConfig:
    return ApiClientConfig(
        base_url="https://api.example.com/v1",
        api_token="test-token-123",
        timeout_seconds=5.0,
        max_retries=max_retries,
        base_backoff_seconds=0.1,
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


def test_rate_limit_429_respects_retry_after_and_recovers() -> None:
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


def test_rate_limit_429_exhausts_retries_and_raises() -> None:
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
        }
    )
    assert cfg.base_url == "https://staging.example.com/v2"
    assert cfg.api_token == "test-token-123"
    assert cfg.timeout_seconds == 15.0
    assert cfg.max_retries == 4
