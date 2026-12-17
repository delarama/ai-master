# Day 24 — Logging, tracing & usage dashboards

**Script:** `day24_observability.py` · **No new deps**

Production questions only have answers if you recorded them. Day 24 wraps the Day 22–23 service with three records:

| record | where | answers |
|---|---|---|
| JSON log lines (`JsonFormatter`) | stderr, or any log pipeline | what happened, filterable by field (`status`, `latency_ms`, ...) |
| a trace id per request (`X-Request-ID`) | response header, every log line, every usage record | "this user got a 503 at 10:02": which calls did we make for them? |
| a usage record per model-call **attempt** | `logs/usage.jsonl` (git-ignored) | cost, tokens, latency, errors, cache hits, Anthropic's `request-id` |

```bash
python day24_observability.py --serve    # traced app; JSON logs to stderr
python day24_observability.py --report   # dashboard from logs/usage.jsonl
```

## Trace at the HTTP layer, not around the call
The SDK retries 429s and 5xx **silently** (twice by default). A timer around `messages.create()` sees one slow success. httpx event hooks on the SDK's own HTTP client (`instrument()`, which returns `client.with_options(http_client=...)`) see every attempt. The test replays a 529 then a 200: two records, both with the same trace id, and the dashboard counts it as a retry that recovered. Call sites don't change at all.

The hook does two careful things:
- **Normal responses:** it calls `response.read()`. httpx caches the body, so the SDK still parses it.
- **Streams** (`text/event-stream`): it does **not** read, because that would consume the stream before the SDK sees it. The attempt is recorded with `streamed: true` and no tokens, and the dashboard says those totals exclude streams. Recording stream usage belongs where the final message is known (Day 23's `done` event).

## Trace ids
- **The middleware** accepts the caller's `X-Request-ID` only if it matches `[A-Za-z0-9._-]{1,64}`. The id is written into log files, so no newlines and no 10 KB ids. Otherwise it generates a uuid4. Either way the id comes back in the response header.
- **It's stored in a `ContextVar`.** Starlette copies the context into the thread pool that runs sync endpoints, so the httpx hook deep inside the SDK call can read it. A test checks the id doesn't leak into the next request.

## Read the access log's latency carefully
For a normal request, `latency_ms` on the `request` line is the whole request. For a **stream** (Day 23) it's the time until the headers went out, because the middleware gets the response back before the body has streamed. That's time-to-first-byte, a useful number but not the full duration. The usage record's `latency_ms` likewise only times the upstream response headers for a stream.

## Operators need the reason, callers don't
Day 22 tells callers only "Server misconfigured." (500) or "Model service unavailable" (503). With JSON logs in place, it now also logs why, with the trace id attached:
- a missing key logs the `make_client` message;
- an upstream failure logs the error class, upstream status and Anthropic's request id.

Bodies and keys are never logged.

## What is never recorded
Prompt and reply text. Usage logs get shipped, copied and kept; customer ads don't belong there. A test sends a fake VIN and checks it isn't in the file.

## Small things that mattered
- **Observability must never break the thing it observes.** A sink that raises (disk full) is logged and swallowed, and the call still succeeds. A model with no price on file costs `0.0` with a warning; it doesn't raise.
- **`JsonlSink` writes under a lock**: 8 threads × 50 writes produce 400 whole lines.
- **p95 is nearest-rank**, so it's always a latency that actually happened.
- **uvicorn adds a `color_message` field** full of ANSI escape codes. The formatter drops it.
- **The demo attaches a handler to its own logger** instead of calling `basicConfig(force=True)`, which would have removed pytest's log-capture handlers.

## Verified on a real server
Without an API key: `/healthz` with `X-Request-ID: smoke-1` echoed the id. `/v1/summarise` gave a 500 "Server misconfigured.", and its JSON access line carried a generated trace id. uvicorn's own logs came out as JSON too.

## Takeaways
- Record per attempt, not per call; retries hide in the gap.
- One id per request, everywhere: header, logs, usage.
- Log numbers, not text.
