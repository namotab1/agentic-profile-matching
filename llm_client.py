"""Shared helpers for calling LLM and embedding APIs: pacing and retries.

Free-tier APIs limit requests per minute, so every call goes through a small rate limiter, and
temporary failures (HTTP 429 rate limits, 5xx server errors, timeouts) are retried with exponential
backoff and jitter. Anything else (a bad API key, an unknown model) fails immediately.
"""
from __future__ import annotations

import random
import time
from typing import Callable, TypeVar

T = TypeVar("T")
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}
RETRYABLE_NAMES = {"RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError"}


class RateLimiter:
    """Guarantees a minimum gap between consecutive calls."""

    def __init__(self, min_interval_s: float = 0.0, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.min_interval_s = min_interval_s
        self._clock, self._sleep = clock, sleep
        self._last: float | None = None

    def wait(self) -> None:
        if self._last is not None and self.min_interval_s > 0:
            remaining = self.min_interval_s - (self._clock() - self._last)
            if remaining > 0:
                self._sleep(remaining)
        self._last = self._clock()


def status_code(exc: Exception) -> int | None:
    code = getattr(exc, "status_code", None)
    if code is None:
        code = getattr(getattr(exc, "response", None), "status_code", None)
    return code


def is_retryable(exc: Exception) -> bool:
    return status_code(exc) in RETRYABLE_STATUS or type(exc).__name__ in RETRYABLE_NAMES


def retry_after_seconds(exc: Exception) -> float | None:
    headers = getattr(getattr(exc, "response", None), "headers", None)
    try:
        value = headers.get("retry-after") if headers is not None else None
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def call_with_retries(
    fn: Callable[[], T],
    *,
    attempts: int = 6,
    base_delay_s: float = 2.0,
    max_delay_s: float = 60.0,
    limiter: RateLimiter | None = None,
    sleep: Callable[[float], None] = time.sleep,
    on_retry: Callable[[int, Exception, float], None] | None = None,
) -> T:
    """Run ``fn`` (paced by ``limiter``), retrying temporary failures with backoff."""
    for attempt in range(1, attempts + 1):
        if limiter is not None:
            limiter.wait()
        try:
            return fn()
        except Exception as exc:
            if attempt == attempts or not is_retryable(exc):
                raise
            delay = min(max_delay_s, base_delay_s * 2 ** (attempt - 1)) * (0.5 + random.random() / 2)
            delay = max(delay, retry_after_seconds(exc) or 0.0)
            if on_retry is not None:
                on_retry(attempt, exc, delay)
            sleep(delay)
    raise RuntimeError("unreachable")
