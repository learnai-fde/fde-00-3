"""HTTP API client with bearer auth, timeouts, bounded backoff, and rate-limit handling."""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import logging
import os
import random
import time
from typing import Any, Callable, Optional

import httpx
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, field_validator

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def get_logger(name: str = "fde_00_3.client") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


class ApiError(Exception):
    """Base error for upstream API failures."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class AuthError(ApiError):
    """Raised immediately on 401/403 authentication or authorization failures."""


class RateLimitError(ApiError):
    """Raised when rate-limit retries are exhausted."""


def _parse_retry_after_seconds(raw_value: str) -> Optional[float]:
    """Parse Retry-After as either non-negative seconds or an HTTP-date."""
    cleaned = raw_value.strip()
    if not cleaned:
        return None

    try:
        seconds = float(cleaned)
        if seconds >= 0.0:
            return seconds
        return None
    except ValueError:
        pass

    try:
        dt = parsedate_to_datetime(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError):
        return None


class ApiClientConfig(BaseModel):
    """Validated settings for ResilientApiClient."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    base_url: AnyHttpUrl = Field(default="https://api.example.com/v1")
    api_token: str = Field(..., min_length=1)
    timeout_seconds: float = Field(default=10.0, gt=0.0, le=120.0)
    max_retries: int = Field(default=3, ge=0, le=10)
    base_backoff_seconds: float = Field(default=0.5, ge=0.0, le=30.0)
    max_retry_delay_seconds: float = Field(default=30.0, ge=0.0, le=300.0)

    @field_validator("base_url")
    @classmethod
    def ensure_http_scheme(cls, value: AnyHttpUrl) -> AnyHttpUrl:
        if value.scheme not in ("http", "https"):
            raise ValueError("base_url must use http or https")
        return value

    @classmethod
    def from_env(cls, environ: Optional[dict[str, str]] = None) -> ApiClientConfig:
        env = environ if environ is not None else dict(os.environ)
        return cls(
            base_url=env.get("API_BASE_URL", "https://api.example.com/v1"),
            api_token=env.get("API_TOKEN", ""),
            timeout_seconds=float(env.get("API_TIMEOUT_SECONDS", 10.0)),
            max_retries=int(env.get("MAX_RETRIES", 3)),
            base_backoff_seconds=float(env.get("BASE_BACKOFF_SECONDS", 0.5)),
            max_retry_delay_seconds=float(env.get("MAX_RETRY_DELAY_SECONDS", 30.0)),
        )


class ResilientApiClient:
    """Wrapper around httpx.Client with safe retries, jitter, and Retry-After support."""

    def __init__(
        self,
        config: ApiClientConfig,
        transport: Optional[httpx.BaseTransport] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self._sleep = sleep_fn
        self._logger = get_logger()
        normalized_base = str(config.base_url).rstrip("/")
        self._client = httpx.Client(
            base_url=normalized_base,
            timeout=config.timeout_seconds,
            headers={
                "Authorization": f"Bearer {config.api_token}",
                "Accept": "application/json",
            },
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> ResilientApiClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _compute_delay(self, attempt: int, response: Optional[httpx.Response]) -> float:
        if response is not None:
            retry_after_header = response.headers.get("Retry-After")
            if retry_after_header is not None:
                parsed_delay = _parse_retry_after_seconds(retry_after_header)
                if parsed_delay is not None:
                    return min(parsed_delay, self.config.max_retry_delay_seconds)

        exp = self.config.base_backoff_seconds * (2 ** attempt)
        jitter = random.uniform(0.0, self.config.base_backoff_seconds)
        return min(exp + jitter, self.config.max_retry_delay_seconds)

    def get_json(
        self,
        path: str,
        params: Optional[dict[str, Any]] = None,
        idempotency_key: Optional[str] = None,
    ) -> dict[str, Any]:
        headers: dict[str, str] = {}
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key

        total_attempts = 1 + self.config.max_retries
        last_error: Optional[Exception] = None

        for attempt in range(total_attempts):
            try:
                response = self._client.get(path, params=params, headers=headers)
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_error = exc
                if attempt >= self.config.max_retries:
                    raise ApiError(
                        f"Network/timeout error after {total_attempts} attempts: {exc}"
                    ) from exc
                delay = self._compute_delay(attempt, None)
                self._logger.warning(
                    "Transient transport error on %s (attempt %d/%d); retrying in %.2fs",
                    path,
                    attempt + 1,
                    total_attempts,
                    delay,
                )
                self._sleep(delay)
                continue

            if response.status_code in (401, 403):
                raise AuthError(
                    f"Authentication/authorization failed with HTTP {response.status_code}",
                    status_code=response.status_code,
                )

            if response.status_code in RETRYABLE_STATUS_CODES:
                if attempt >= self.config.max_retries:
                    if response.status_code == 429:
                        raise RateLimitError(
                            f"Rate limit exceeded after {total_attempts} attempts",
                            status_code=429,
                        )
                    raise ApiError(
                        f"Upstream error HTTP {response.status_code} after {total_attempts} attempts",
                        status_code=response.status_code,
                    )
                delay = self._compute_delay(attempt, response)
                self._logger.warning(
                    "Retryable HTTP %d on %s (attempt %d/%d); retrying in %.2fs",
                    response.status_code,
                    path,
                    attempt + 1,
                    total_attempts,
                    delay,
                )
                self._sleep(delay)
                continue

            if response.status_code >= 400:
                raise ApiError(
                    f"Non-retryable client error HTTP {response.status_code}",
                    status_code=response.status_code,
                )

            return response.json()

        raise ApiError(f"Request failed: {last_error}")
