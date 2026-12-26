"""Day 07 — Error handling, retries & rate limits.

Which API failures are worth retrying, and how long to wait between tries.

- Retry: 429 rate limits, 5xx server errors (incl. 529 overloaded), connection errors.
  A 429 often carries a `retry-after` header: wait at least that long.
- Don't retry: other 4xx (bad request, auth, not found). Same request, same failure.
- Back off exponentially with jitter so many clients don't retry in lockstep.

The SDK already retries twice by default (`max_retries`). This script turns that off
(`client.with_options(max_retries=0)`) so the retry logic is visible and testable;
in real code, tuning `max_retries` / `timeout` on the client is usually enough.
"""

import math
import random
import time
from collections.abc import Callable
from typing import Any

import anthropic

from common import (
    BUYER_OPENING,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    SELLER_SYSTEM_PROMPT,
    final_answer,
    friendly_api_errors,
    make_client,
)


def is_retryable(exc: Exception) -> bool:
    """True for failures that may succeed if the same request is sent again.

    Mirrors the SDK's own rules, since this loop replaces its retries: the API's
    `x-should-retry` header wins when present; otherwise retry timeouts (408),
    conflicts (409), rate limits (429) and server errors (5xx, incl. 529 overload).
    """
    if isinstance(exc, anthropic.APIConnectionError):  # includes timeouts
        return True
    if isinstance(exc, anthropic.APIStatusError):
        hint = exc.response.headers.get("x-should-retry")
        if hint in ("true", "false"):
            return hint == "true"
        return exc.status_code in (408, 409, 429) or exc.status_code >= 500
    return False


def _seconds(value: str | None, scale: float = 1.0) -> float | None:
    try:
        seconds = float(value) * scale if value is not None else None
    except ValueError:
        return None  # HTTP-date form or junk: fall back to our own backoff
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return None  # "inf" would crash time.sleep(); "nan"/negative mean nothing
    return seconds


def retry_after_seconds(exc: Exception) -> float | None:
    """The server's requested wait, if any: `retry-after-ms` (more precise) first,
    then `retry-after` in seconds."""
    response = getattr(exc, "response", None)
    if response is None:
        return None
    ms = _seconds(response.headers.get("retry-after-ms"), scale=0.001)
    return ms if ms is not None else _seconds(response.headers.get("retry-after"))


def backoff_delay(
    attempt: int,
    base: float = 1.0,
    cap: float = 30.0,
    retry_after: float | None = None,
    rand: Callable[[], float] = random.random,
) -> float:
    """Seconds to wait before retry number `attempt` (1-based).

    Exponential (base, 2*base, 4*base, ...) capped at `cap`, with "full jitter"
    (a random point in [0, delay]); never shorter than the server's retry-after.
    """
    delay = min(cap, base * 2 ** (attempt - 1)) * rand()
    return max(delay, retry_after or 0.0)


def create_with_retry(
    client: anthropic.Anthropic,
    max_attempts: int = 4,
    sleep: Callable[[float], None] = time.sleep,
    max_wait: float = 60.0,
    **request: Any,
) -> anthropic.types.Message:
    """`messages.create(**request)`, retrying transient failures with backoff.

    If the server asks for a longer wait than `max_wait` seconds, the error is
    raised at once: better to fail visibly than to hang a script for an hour.
    """
    if max_attempts < 1:  # else the loop never runs and we'd hit "unreachable" below
        raise ValueError(f"max_attempts must be at least 1, got {max_attempts}")
    no_sdk_retries = client.with_options(max_retries=0)
    for attempt in range(1, max_attempts + 1):
        try:
            return no_sdk_retries.messages.create(**request)
        except anthropic.APIError as exc:
            retry_after = retry_after_seconds(exc)
            if attempt == max_attempts or not is_retryable(exc):
                raise
            if retry_after is not None and retry_after > max_wait:
                raise
            wait = backoff_delay(attempt, retry_after=retry_after)
            print(f"attempt {attempt} failed ({type(exc).__name__}); retrying in {wait:.1f}s")
            sleep(wait)
    raise AssertionError("unreachable")  # loop always returns or raises


if __name__ == "__main__":
    with friendly_api_errors():
        reply = create_with_retry(
            make_client(),
            model=DEFAULT_MODEL,
            max_tokens=DEFAULT_MAX_TOKENS,
            system=SELLER_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": BUYER_OPENING}],
        )
        print(final_answer(reply))
