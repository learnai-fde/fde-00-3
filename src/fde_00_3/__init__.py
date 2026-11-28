"""Module 00.3 companion package: resilient HTTP API client."""

from fde_00_3.client import (
    ApiClientConfig,
    ApiError,
    AuthError,
    RateLimitError,
    ResilientApiClient,
)

__all__ = [
    "ApiClientConfig",
    "ApiError",
    "AuthError",
    "RateLimitError",
    "ResilientApiClient",
]
