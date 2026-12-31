"""Day 23 — Streaming over HTTP with Server-Sent Events (SSE).

Day 02 streamed tokens to a terminal; Day 22 put prompts behind HTTP but made
the caller wait for the whole reply. Today the two meet: Day 22's summary
endpoint gets a streaming twin, so a browser or app can show text as it arrives.

    POST /v1/summarise/stream   {"ad": "..."}   ->   text/event-stream

    event: delta          id: 1, 2, ...   data: {"text": "2018 Honda"}
    event: done                           data: {"complete": true, "usage": {...}, ...}
    event: error                          data: {"status": 503, "detail": "..."}

SSE is plain HTTP: one long response of `field: value` lines, with a blank line
ending each event. Browsers read it with `EventSource` (GET only) or `fetch`;
anything else can parse it in a dozen lines (`parse_sse` below).

The hard part isn't sending text, it's failing well once you've started:

- **Before the first byte**, errors are still real HTTP statuses. The upstream
  stream is opened inside the endpoint, so a rate limit is a 429 with
  `Retry-After`, and a bad body is a 422, exactly as in Day 22.
- **After the first byte**, the status (200) is already sent. A failure becomes
  an `error` event; the stream never just stops, so a client can always tell
  "finished" from "cut off".
- **A cut-off answer** (`max_tokens`, refusal) ends with `done` and
  `"complete": false`: the text already shown must be treated as partial.
- **If the caller hangs up**, the upstream stream is closed, so we stop paying
  for tokens nobody will read.

Usage:
    python day23_sse_streaming.py            # demo: one streamed request, in-process
    python day23_sse_streaming.py --serve    # http://127.0.0.1:8000
    curl -N localhost:8000/v1/summarise/stream -H 'content-type: application/json' \\
         -d '{"ad": "2018 Honda Civic EX, 92,000 km, asking $17,500"}'
"""

import json
import logging
import sys
from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

import anthropic
from fastapi import Depends, FastAPI
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

import common
from common import DEFAULT_MODEL
from day19_regression_evals import PROMPTS, summary_request
from day22_fastapi_endpoint import SAMPLE_AD, AdRequest, ClientFactory, translate
from day22_fastapi_endpoint import create_app as create_base_app
from pricing import usage_cost

log = logging.getLogger(__name__)

SSE_HEADERS = {
    "Cache-Control": "no-cache",  # a cached stream is a broken stream
    "X-Accel-Buffering": "no",  # stop nginx from buffering the whole response
}


# --- the wire format ------------------------------------------------------------------


def sse(event: str, data: Any, id: int | None = None) -> str:
    """One SSE frame. Data goes out as JSON, which never contains a raw newline,
    so model text with blank lines can't end the event early."""
    if not event or any(c in event for c in "\r\n"):
        raise ValueError(f"Invalid SSE event name: {event!r}")
    lines = [f"event: {event}"]
    if id is not None:
        lines.append(f"id: {id}")
    lines.append(f"data: {json.dumps(data, ensure_ascii=False)}")
    return "\n".join(lines) + "\n\n"


@dataclass(frozen=True)
class Event:
    event: str
    data: Any
    id: str | None = None


def _decode(payload: str) -> Any:
    """Our events carry JSON, but SSE data is free text: keep anything else as a string,
    so one plain `data: ping` (from a proxy or another server) can't crash the reader."""
    try:
        return json.loads(payload)
    except ValueError:
        return payload


def parse_sse(lines: Iterable[str]) -> Iterator[Event]:
    """Parse an SSE stream line by line (the client side of `sse`).

    Follows the spec's rules: `:` lines are comments (keep-alives), one optional
    space after the colon is dropped, a leading byte-order mark is ignored, an
    empty `event:` means "message", several `data:` lines join with newlines,
    and an event only fires at a blank line, so a cut-off final event is dropped.
    The last `id` carries over to later events until a new one arrives; it's what
    a reconnecting client sends back as `Last-Event-ID`.
    """
    event, id_ = "message", None
    data: list[str] = []
    for lineno, raw in enumerate(lines):
        line = raw.rstrip("\r\n")
        if lineno == 0:
            line = line.removeprefix("\ufeff")  # a leading BOM is not part of the first field
        if not line:
            if data:
                # An empty `event:` field means the default type, not an event named "".
                yield Event(event or "message", _decode("\n".join(data)), id_)
            event, data = "message", []  # the id is NOT reset: it carries over
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "event":
            event = value
        elif field == "data":
            data.append(value)
        elif field == "id" and "\0" not in value:  # the spec ignores ids with NUL
            id_ = value


# --- the server side ------------------------------------------------------------------


def frames(stream: Any, stack: ExitStack) -> Iterator[str]:
    """SSE frames for an already-open message stream. Always closes `stack`, even
    when the caller disconnects (Starlette closes the generator, `with` runs)."""
    with stack:
        n, sent_text = 0, False
        try:
            for text in stream.text_stream:
                n += 1
                sent_text = sent_text or bool(text.strip())
                yield sse("delta", {"text": text}, id=n)
            # Build the final frame inside the try too: if pricing or the usage
            # fields fail, the caller still gets an error event, not a silent end.
            done = done_frame(stream.get_final_message(), sent_text)
        except anthropic.APIError as exc:
            err = translate(exc)
            yield sse("error", {"status": err.status, "detail": err.detail})
            return
        except Exception:  # headers are gone: an error event is the only signal left
            log.exception("stream failed mid-response")
            yield sse("error", {"status": 500, "detail": "Stream interrupted."})
            return
        yield done


def done_frame(final: Any, sent_text: bool = True) -> str:
    """The terminal `done` event: whether the answer is complete, plus usage and cost.

    An empty summary (e.g. only a thinking block) is not complete: Day 22 answers it
    with a 502, so the streaming twin must not call the same reply a success.
    """
    warning = common.stop_warning(final.stop_reason)
    if warning is None and not sent_text:
        warning = "Model returned an empty summary."
    return sse(
        "done",
        {
            "complete": warning is None,
            "warning": warning,
            "stop_reason": final.stop_reason,
            "model": DEFAULT_MODEL,
            "usage": {
                "input_tokens": final.usage.input_tokens,
                "output_tokens": final.usage.output_tokens,
            },
            "cost_usd": round(usage_cost(DEFAULT_MODEL, final.usage), 6),
        },
    )


def create_app(client_factory: ClientFactory | None = None, api_key: str | None = None) -> FastAPI:
    """Day 22's app (same auth, same pooled client) plus the streaming route."""
    app = create_base_app(client_factory, api_key)
    app.version = "0.23.0"
    get_client = app.state.get_client

    @app.post("/v1/summarise/stream", dependencies=[Depends(app.state.check_key)])
    def summarise_stream(body: AdRequest) -> StreamingResponse:
        stack = ExitStack()
        # Entering the stream sends the request, so upstream errors raised here
        # (rate limit, bad key, outage) still become proper HTTP statuses.
        request = summary_request(PROMPTS["v2"], body.ad)
        stream = stack.enter_context(get_client().messages.stream(**request))
        return StreamingResponse(
            frames(stream, stack),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
            # Belt and braces: if the response is dropped before the generator
            # starts, its `with` never runs. ExitStack.close() is idempotent.
            background=BackgroundTask(stack.close),
        )

    return app


# --- demo -----------------------------------------------------------------------------


def demo(client_factory: ClientFactory | None = None) -> list[Event]:
    """Stream one summary through the whole app in-process, printing as it arrives."""
    from fastapi.testclient import TestClient

    events = []
    with (
        TestClient(create_app(client_factory, api_key="")) as http,
        http.stream("POST", "/v1/summarise/stream", json={"ad": SAMPLE_AD}) as response,
    ):
        print(f"POST /v1/summarise/stream -> {response.status_code} ", end="")
        print(response.headers.get("content-type"))
        for event in parse_sse(response.iter_lines()):
            events.append(event)
            if event.event == "delta":
                print(event.data["text"], end="", flush=True)
            else:
                print(f"\n[{event.event}] {event.data}")
    return events


if __name__ == "__main__":
    if "--serve" in sys.argv[1:]:
        import uvicorn

        uvicorn.run(create_app(), host="127.0.0.1", port=8000)
    else:
        demo()
