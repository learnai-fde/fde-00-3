# fde-00-3 — HTTP APIs, Auth, Retries & Rate Limits

Companion repository for **LearnAI.dev — FDE Roadmap · Module 00.3**.

## What This Project Demonstrates

- **Typed runtime configuration (`ApiClientConfig`):** Validates HTTP/HTTPS `base_url`, non-empty `api_token`, timeouts, retry limits, and retry delay caps via Pydantic v2, loading `.env` via `python-dotenv` and reading environment variables in `from_env()`.
- **Fail-fast vs. retryable error handling:** Immediately raises `AuthError` on HTTP `401`/`403` and `ApiError` on non-retryable `4xx` errors, while retrying transient `429`, `5xx`, and network/timeout failures.
- **Rate-limit & backoff safeguards:** Parses numeric and HTTP-date `Retry-After` headers, falls back to exponential backoff with jitter when malformed or absent, and caps every sleep interval at `max_retry_delay_seconds`.
- **Offline deterministic testing:** Verifies client behavior using `httpx.MockTransport` and `pytest` without live external network calls.

## Project Structure

```text
fde-00-3/
├── .env.example
├── .gitignore
├── pyproject.toml
├── README.md
├── src/
│   └── fde_00_3/
│       ├── __init__.py
│       └── client.py
└── tests/
    └── test_client.py
