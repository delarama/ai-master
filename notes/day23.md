# Day 23 — Streaming over HTTP (SSE)

**Script:** `day23_sse_streaming.py` · **No new deps** (FastAPI's `StreamingResponse`)

Day 22's summary endpoint gets a streaming twin on the same app (same auth, same pooled client, same request via `summary_request()`):

```bash
curl -N localhost:8000/v1/summarise/stream -H 'content-type: application/json' \
     -d '{"ad": "2018 Honda Civic EX, 92,000 km, asking $17,500"}'
```
```
event: delta
id: 1
data: {"text": "2018 Honda"}

event: done
data: {"complete": true, "warning": null, "stop_reason": "end_turn", "usage": {...}, "cost_usd": 0.00054}
```

## The format in one paragraph
SSE is a single long HTTP response with `Content-Type: text/event-stream`. Each event is a few `field: value` lines (`event`, `data`, `id`) and ends at a **blank line**. `:` lines are comments, often used as keep-alives. Browsers read it with `EventSource` (GET only, so a POST like ours uses `fetch` and a reader). Anything else can parse it in a dozen lines: `parse_sse()`.

## Gotchas
- **Model text can contain blank lines**, and a blank line ends an event. Sending raw text in `data:` lets a reply cut its own event short, or even forge an `event: done`. Every payload goes out as JSON, which never contains a raw newline, and a test tries exactly that forgery.
- **The status code is sent with the first byte.** After that, a failure can't become a 429 or 503. So the upstream stream is *opened* inside the endpoint (entering `messages.stream()` sends the request): a rate limit, bad key or outage is still a real status with `Retry-After`. Only failures after the first byte become `event: error`.
- **A stream must never just stop.** Every stream ends in `done` or `error`, so a client can tell "finished" from "connection dropped". A cut-off answer (`max_tokens`, refusal) ends with `done` and `"complete": false`, and the client must treat the text it showed as partial.
- **Hanging up should stop the spending.** When the caller disconnects, Starlette closes the generator, its `with` block exits, and the upstream stream is closed. A smoke test on real uvicorn hung up after 2 of 10 chunks, and upstream closed straight away. A `BackgroundTask` also closes it in case the generator never started (`ExitStack.close()` is idempotent).
- **Proxies buffer.** `Cache-Control: no-cache` and `X-Accel-Buffering: no` stop caches and nginx from holding the stream until it's complete. Use `curl -N` (no buffering) when testing by hand.
- **Even the last frame can fail.** The `done` event prices the usage; if that raised (say, a model with no price on file), the stream would end with no terminal event. It's built inside the same `try` block, so the caller gets an `error` event instead. (Fixed in an upkeep run, with a test.)
- **IDs carry over.** Per the spec, the last `id:` stays set until a new one arrives, so `done` carries the last delta's id. That's what a reconnecting client sends back as `Last-Event-ID`. `parse_sse()` first reset it after every event; it now follows the spec, ignores ids containing NUL, and lets an empty `id:` reset it.
- **Unexpected errors mid-stream** are logged server-side and sent as a generic `"Stream interrupted."`, never with the exception text.

## Verified on a real server
Against uvicorn with a fake model emitting a chunk every 0.7 s, the deltas arrived 0.7 s apart (really streamed, not buffered), the body `"   "` got a 422, and disconnecting mid-stream closed upstream.

## Takeaways
- Decide which errors happen before the first byte and which after; they need different channels.
- Always end with an explicit terminal event.
- JSON-encode every payload; never put raw model text on the wire.
