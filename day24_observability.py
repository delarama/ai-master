"""Day 24 — Logging, tracing & usage dashboards.

Days 22–23 run prompts as a service. Once something is in production, the
questions change: what did yesterday cost? Which requests were slow? Did that
user's 503 come from us or from upstream? Is the cache actually being hit? You
can only answer what you recorded, so today the service records three things:

1. **Structured logs**: one JSON object per line (`JsonFormatter`), so a log
   pipeline can filter on fields instead of grepping prose.
2. **A trace id per request**: accepted from `X-Request-ID` or generated,
   returned in the response, and stamped on every log line and usage record
   made while handling it. One id ties a user's complaint to everything we did.
3. **A usage record per model call attempt**: tokens, cost, latency, status and
   Anthropic's own `request-id` (quote it to support), appended to a JSONL file
   that a dashboard (`render_dashboard`) summarises.

Usage is captured at the HTTP layer, with httpx event hooks on the SDK's own
HTTP client, not around `messages.create`. That's deliberate: the SDK retries
429s and 5xx **silently**, so a wrapper around the call sees one slow success
where the wire saw an overload and a retry. The hook sees every attempt.

What is never recorded: prompt or reply text. Usage logs get copied, shipped
and kept for months; customer ads don't belong in them.

Usage:
    python day24_observability.py              # demo: traced requests, then the dashboard
    python day24_observability.py --report     # dashboard from logs/usage.jsonl
    python day24_observability.py --serve      # Day 22+23 app with tracing and JSON logs
"""

import argparse
import contextvars
import json
import logging
import math
import re
import sys
import tempfile
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

import anthropic
import httpx2
from anthropic import DefaultHttpxClient
from fastapi import FastAPI, Request, Response

import common
from pricing import cache_write_1h, format_usd, tokens_cost

ROOT = Path(__file__).resolve().parent
USAGE_LOG = ROOT / "logs" / "usage.jsonl"  # logs/ is git-ignored
TRACED_PATHS = ("/v1/messages", "/v1/messages/count_tokens")
REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")  # what we accept from callers

# The current request's trace id. Context variables follow the request into
# Starlette's thread pool, so code deep inside a sync endpoint can read it.
trace_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("trace_id", default=None)


# --- structured logging ---------------------------------------------------------------

# Record attributes that aren't `extra` fields. `color_message` is uvicorn's copy of
# the message with terminal colour codes: noise (and escape bytes) in a log file.
_STANDARD_ATTRS = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "color_message"}


class JsonFormatter(logging.Formatter):
    """One JSON object per line: timestamp, level, logger, message, trace id, and
    any `extra={...}` fields, so `log.info("done", extra={"latency_ms": 12})` is
    searchable as a number, not buried in text."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if trace_id := trace_id_var.get():
            entry["trace_id"] = trace_id
        for key, value in vars(record).items():
            if key in _STANDARD_ATTRS:
                continue
            if key in entry and entry[key] != value:
                key = f"extra_{key}"  # never let extra={"level": ...} overwrite a core field
            entry[key] = value
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def configure_logging(level: int = logging.INFO, stream: TextIO | None = None) -> None:
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=level, handlers=[handler], force=True)


log = logging.getLogger("ai_master")


# --- usage records --------------------------------------------------------------------


@dataclass(frozen=True)
class UsageRecord:
    """One HTTP attempt against the Messages API. Never holds prompt or reply text."""

    ts: str
    trace_id: str | None
    request_id: str | None  # Anthropic's id for this attempt: quote it to support
    path: str
    status: int
    latency_ms: float
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    cost_usd: float = 0.0
    stop_reason: str | None = None
    error_type: str | None = None
    streamed: bool = False  # usage arrives inside the stream, after this hook runs


def record_from_response(response: httpx2.Response, latency_ms: float) -> UsageRecord | None:
    """Build a record from one API response, or None for paths we don't trace."""
    path = response.request.url.path
    if path not in TRACED_PATHS:
        return None
    base: dict[str, Any] = {
        "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
        "trace_id": trace_id_var.get(),
        "request_id": response.headers.get("request-id"),
        "path": path,
        "status": response.status_code,
        "latency_ms": round(latency_ms, 1),
    }
    if response.headers.get("content-type", "").startswith("text/event-stream"):
        # Reading here would consume the stream before the SDK sees it.
        return UsageRecord(**base, streamed=True)
    response.read()  # safe for normal responses: httpx caches the body for the SDK
    try:
        body = json.loads(response.content)
    except ValueError:
        body = {}
    if not isinstance(body, dict):
        body = {}
    if response.status_code >= 400:
        error = body.get("error")
        return UsageRecord(
            **base, error_type=error.get("type") if isinstance(error, dict) else None
        )
    usage = body.get("usage") or {}
    model = body.get("model")
    counts: dict[str, Any] = {
        "input_tokens": usage.get("input_tokens") or 0,
        "output_tokens": usage.get("output_tokens") or 0,
        "cache_write_tokens": usage.get("cache_creation_input_tokens") or 0,
        "cache_read_tokens": usage.get("cache_read_input_tokens") or 0,
    }
    # 1-hour cache writes cost more than 5-minute ones; the usage says which were which.
    cost = price(model, counts, cache_write_1h(usage), usage.get("speed") or "standard")
    extra: dict[str, Any] = {"cost_usd": round(cost, 8)}
    return UsageRecord(**base, **counts, **extra, model=model, stop_reason=body.get("stop_reason"))


def price(
    model: str | None, counts: dict[str, Any], write_1h: int = 0, speed: str = "standard"
) -> float:
    """Cost of one call; 0.0 (and a warning) for a model with no price on file, so
    a new model never breaks the request that's being recorded."""
    if not model:
        return 0.0
    try:
        return tokens_cost(
            model,
            counts["input_tokens"],
            counts["output_tokens"],
            counts["cache_write_tokens"],
            counts["cache_read_tokens"],
            cache_write_1h_tokens=write_1h,
            speed=speed,
        )
    except ValueError:
        log.warning("no price on file", extra={"model": model})
        return 0.0


class JsonlSink:
    """Append records to a JSONL file. Thread-safe: sync endpoints run in a pool."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    def __call__(self, record: UsageRecord) -> None:
        line = json.dumps(asdict(record))
        with self._lock:
            common.append_line(self.path, line)  # never glued onto a torn last line


class Tracer:
    """httpx event hooks that time each attempt and hand a UsageRecord to `sink`."""

    def __init__(self, sink: Callable[[UsageRecord], None]):
        self.sink = sink

    def on_request(self, request: httpx2.Request) -> None:
        request.extensions["ai_master_t0"] = time.perf_counter()

    def on_response(self, response: httpx2.Response) -> None:
        t0 = response.request.extensions.get("ai_master_t0", time.perf_counter())
        try:
            record = record_from_response(response, (time.perf_counter() - t0) * 1000)
            if record:
                self.sink(record)
        except Exception:  # observability must never break the call it observes
            log.exception("failed to record usage")

    def hooks(self) -> dict[str, list[Callable[..., None]]]:
        return {"request": [self.on_request], "response": [self.on_response]}


def instrument(
    client: anthropic.Anthropic,
    sink: Callable[[UsageRecord], None],
    transport: httpx2.BaseTransport | None = None,
) -> anthropic.Anthropic:
    """A copy of `client` whose HTTP layer records every attempt. Call sites don't change."""
    http = DefaultHttpxClient(transport=transport, event_hooks=Tracer(sink).hooks())
    return client.with_options(http_client=http)


# --- request tracing for the web app --------------------------------------------------


def trace_id_from(header: str | None) -> str:
    """Use the caller's X-Request-ID if it's sane, else make one. Never trust it
    blindly: it ends up in log files, so no newlines and no 10 KB ids."""
    if header and REQUEST_ID_RE.fullmatch(header):
        return header
    return uuid.uuid4().hex


def add_request_tracing(app: FastAPI) -> FastAPI:
    """Middleware: trace id in, trace id out, one access log line per request."""

    @app.middleware("http")
    async def tracing(request: Request, call_next: Callable[..., Any]) -> Response:
        trace_id = trace_id_from(request.headers.get("x-request-id"))
        token = trace_id_var.set(trace_id)
        t0 = time.perf_counter()
        try:
            response: Response = await call_next(request)
        except Exception:
            log.exception("unhandled error", extra={"path": request.url.path})
            raise
        finally:
            trace_id_var.reset(token)
        response.headers["X-Request-ID"] = trace_id
        log.info(
            "request",
            extra={
                "trace_id": trace_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            },
        )
        return response

    return app


def create_traced_app(
    sink: Callable[[UsageRecord], None],
    client_factory: Callable[[], anthropic.Anthropic] | None = None,
    transport: httpx2.BaseTransport | None = None,
) -> FastAPI:
    """Day 23's app (which includes Day 22's), with tracing on requests and model calls."""
    from day23_sse_streaming import create_app

    base = client_factory or common.make_client
    return add_request_tracing(create_app(lambda: instrument(base(), sink, transport), api_key=""))


# --- the dashboard --------------------------------------------------------------------


def load_records(path: Path) -> list[UsageRecord]:
    """Read a usage log. Fields this version doesn't know are skipped (and reported
    once), so an older dashboard can still read a log written by newer code.
    Missing or malformed fields are still an error, with the line number."""
    known = {f.name for f in fields(UsageRecord)}
    records, unknown, torn = [], set(), 0
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise TypeError("not a JSON object")
                unknown |= row.keys() - known
                record = UsageRecord(**{k: v for k, v in row.items() if k in known})
                _check_numbers(record)
                records.append(record)
            except json.JSONDecodeError:
                # Not JSON at all: a torn write from a crash mid-append (common.append_line
                # keeps it on its own line). Skip it rather than lose the whole dashboard.
                torn += 1
            except (ValueError, TypeError) as exc:  # valid JSON, wrong shape: real damage
                raise ValueError(f"{path.name}:{lineno}: bad usage record ({exc})") from None
    if torn:
        log.warning("skipped torn log lines", extra={"lines": torn})
    if unknown:
        log.warning("ignored unknown usage fields", extra={"fields": sorted(unknown)})
    return records


_NUMERIC_FIELDS = (
    "status", "latency_ms", "input_tokens", "output_tokens",
    "cache_write_tokens", "cache_read_tokens", "cost_usd",
)  # fmt: skip


def _check_numbers(record: UsageRecord) -> None:
    """Dataclasses don't check types: a hand-edited "12" would load, then break the sums."""
    for name in _NUMERIC_FIELDS:
        value = getattr(record, name)
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"{name} must be a number, got {value!r}")


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile: always an observed value, no interpolation."""
    if not values:
        raise ValueError("percentile of no values")
    if not 0 <= p <= 100 or math.isnan(p):
        raise ValueError(f"percentile must be 0-100, got {p}")  # 150 was an IndexError
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


@dataclass(frozen=True)
class Stats:
    calls: int
    errors: int
    p50_ms: float
    p95_ms: float
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cost_usd: float

    @property
    def error_rate(self) -> float:
        return self.errors / self.calls if self.calls else 0.0

    @property
    def cache_hit_share(self) -> float:
        """Share of input tokens served from cache (reads are ~10x cheaper)."""
        total = self.input_tokens + self.cache_read_tokens
        return self.cache_read_tokens / total if total else 0.0


def stats(records: Iterable[UsageRecord]) -> Stats:
    rows = list(records)
    latencies = [r.latency_ms for r in rows] or [0.0]
    return Stats(
        calls=len(rows),
        errors=sum(r.status >= 400 for r in rows),
        p50_ms=percentile(latencies, 50),
        p95_ms=percentile(latencies, 95),
        input_tokens=sum(r.input_tokens for r in rows),
        output_tokens=sum(r.output_tokens for r in rows),
        cache_read_tokens=sum(r.cache_read_tokens for r in rows),
        cost_usd=sum(r.cost_usd for r in rows),
    )


def group_by(records: Iterable[UsageRecord], key: Callable[[UsageRecord], str]) -> dict[str, Stats]:
    groups: dict[str, list[UsageRecord]] = defaultdict(list)
    for r in records:
        groups[key(r)].append(r)
    return {k: stats(v) for k, v in sorted(groups.items())}


def retried_traces(records: Iterable[UsageRecord]) -> int:
    """Traces where some attempt failed and a later one succeeded: the SDK's silent retries."""
    by_trace: dict[str, list[int]] = defaultdict(list)
    for r in records:
        if r.trace_id:
            by_trace[r.trace_id].append(r.status)
    return sum(
        any(s >= 400 for s in statuses) and statuses[-1] < 400 for statuses in by_trace.values()
    )


def render_dashboard(records: Sequence[UsageRecord]) -> str:
    if not records:
        return "No model calls recorded yet."
    header = (
        f"{'':<22}{'calls':>6}{'errors':>8}{'p50 ms':>9}{'p95 ms':>9}"
        f"{'in tok':>9}{'out tok':>9}{'cache':>7}{'cost':>12}"
    )

    def row(label: str, s: Stats) -> str:
        return (
            f"{label[:21]:<22}{s.calls:>6}{s.error_rate:>8.0%}{s.p50_ms:>9.0f}{s.p95_ms:>9.0f}"
            f"{s.input_tokens:>9,}{s.output_tokens:>9,}{s.cache_hit_share:>7.0%}"
            f"{format_usd(s.cost_usd):>12}"
        )

    lines = [header, row("all", stats(records))]
    for title, key in [
        ("by day", lambda r: r.ts[:10]),
        ("by model", lambda r: r.model or "(error/stream)"),
        ("by status", lambda r: str(r.status)),
    ]:
        lines.append(f"-- {title}")
        lines += [row(k, s) for k, s in group_by(records, key).items()]
    streamed = sum(r.streamed for r in records)
    lines.append("")
    lines.append(
        f"Requests whose first attempt failed but a retry succeeded: {retried_traces(records)}"
    )
    if streamed:
        lines.append(f"{streamed} streamed call(s): tokens and cost are not in these totals.")
    return "\n".join(lines)


# --- demo -----------------------------------------------------------------------------


def demo(
    client_factory: Callable[[], anthropic.Anthropic] | None = None,
    path: Path | None = None,
    transport: httpx2.BaseTransport | None = None,
) -> list[UsageRecord]:
    """Send two traced requests through the app, then print the dashboard."""
    from fastapi.testclient import TestClient

    from day22_fastapi_endpoint import SAMPLE_AD

    path = path or Path(tempfile.mkdtemp()) / "usage.jsonl"
    handler = logging.StreamHandler(sys.stdout)  # our logger only: leave root logging alone
    handler.setFormatter(JsonFormatter())
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        with TestClient(create_traced_app(JsonlSink(path), client_factory, transport)) as http:
            for request_id in ["demo-1", "demo-2"]:
                r = http.post(
                    "/v1/summarise", json={"ad": SAMPLE_AD}, headers={"X-Request-ID": request_id}
                )
                print(f"-> {r.status_code}, X-Request-ID: {r.headers.get('x-request-id')}")
    finally:
        log.removeHandler(handler)
    records = load_records(path) if path.exists() else []
    print()
    print(render_dashboard(records))
    return records


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Day 24: tracing and usage dashboards")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--report", action="store_true", help=f"dashboard from {USAGE_LOG}")
    group.add_argument("--serve", action="store_true", help="run the traced app on :8000")
    args = parser.parse_args(argv)
    if args.report:
        print(render_dashboard(load_records(USAGE_LOG)) if USAGE_LOG.exists() else "No log yet.")
    elif args.serve:
        import uvicorn

        configure_logging()
        app = create_traced_app(JsonlSink(USAGE_LOG))
        uvicorn.run(app, host="127.0.0.1", port=8000, log_config=None)
    else:
        demo()


if __name__ == "__main__":
    main()
