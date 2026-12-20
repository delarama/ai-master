# Day 07 — Error handling, retries & rate limits

**Script:** `day07_retries.py`

## What it shows
- **Classify before retrying.** Retry `RateLimitError` (429), server errors (5xx, incl. 529 overloaded) and `APIConnectionError` (incl. timeouts). Don't retry other 4xx: a bad request or bad key fails the same way every time.
- **Honour `retry-after`.** A 429 tells you how long to wait; never retry sooner.
- **Exponential backoff with full jitter**: wait a random time in `[0, base × 2^(n-1)]`, capped. Jitter stops many clients from retrying in lockstep and causing a fresh spike.
- **Inject `sleep`** so retry logic is testable instantly; tests use real SDK error objects.

## The SDK already does this
`anthropic.Anthropic(max_retries=2)` (the default) retries 408/409/429/5xx and connection errors with backoff. Usually you just tune it:

```python
client = anthropic.Anthropic(max_retries=5, timeout=60.0)
client.with_options(max_retries=0).messages.create(...)  # per-call override
```

Write your own loop only when you need something extra (logging each attempt, a circuit breaker, a fallback model). If you do, set `max_retries=0` so the two layers don't multiply (2 SDK retries × 4 attempts = 12 calls).

## Match the rules you replace
`create_with_retry` turns the SDK's retries off (`max_retries=0`) and does its own. That means it must be at least as smart as what it replaced. It now follows the SDK's rules:
- **The API's hint wins:** `x-should-retry: true/false` decides when present.
- **Otherwise retry** 408, 409, 429 and 5xx (529 overload included).
- **Wait** for `retry-after-ms` if sent, else `retry-after` in seconds.

An earlier version skipped 408/409 and the hint, so it gave up on requests the SDK would have retried.

## Takeaways
- Catch errors most-specific-first; a single broad `except` hides whether a retry is worth it.
- Total wall time can be `timeout × attempts` plus backoff, so budget for it.
- Rate limits are per-org and per-model; spreading load over time beats hammering with retries.
