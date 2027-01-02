import io
import json
import logging
import threading

import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient
from sdk_fake import api_message

import day24_observability as d24
from day22_fastapi_endpoint import SAMPLE_AD
from day24_observability import (
    JsonFormatter,
    JsonlSink,
    UsageRecord,
    add_request_tracing,
    create_traced_app,
    demo,
    instrument,
    load_records,
    percentile,
    record_from_response,
    render_dashboard,
    retried_traces,
    stats,
    trace_id_from,
    trace_id_var,
)

MODEL = "claude-sonnet-5-5"
OK = api_message("msg_1", [{"type": "text", "text": "2018 Honda Civic, $17,500"}], "end_turn")
OVERLOADED = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}


class Replay:
    """A mock transport replaying (status, body, headers) in order and keeping requests."""

    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []

    def __call__(self, request):
        self.requests.append(request)
        status, body, headers = self.responses[len(self.requests) - 1]
        if isinstance(body, str):
            return httpx2.Response(status, text=body, headers=headers)
        return httpx2.Response(status, json=body, headers=headers)

    @property
    def transport(self):
        return httpx2.MockTransport(self)


def ok(body=OK, request_id="req_ok"):
    return (200, body, {"request-id": request_id})


def traced(replay, max_retries=2):
    records = []
    client = anthropic.Anthropic(api_key="test-key", max_retries=max_retries)
    return instrument(client, records.append, replay.transport), records


def ask(client, text="Summarise this ad"):
    return client.messages.create(
        model=MODEL, max_tokens=100, messages=[{"role": "user", "content": text}]
    )


def record(**kw):
    base = {"ts": "2026-12-17T10:00:00+00:00", "trace_id": None, "request_id": None}
    base |= {"path": "/v1/messages", "status": 200, "latency_ms": 100.0}
    return UsageRecord(**(base | kw))


# --- capturing usage at the HTTP layer ------------------------------------------------


def test_a_call_is_recorded_with_tokens_cost_and_request_id():
    client, records = traced(Replay(ok()))
    assert ask(client).content[0].text.startswith("2018")  # the SDK still gets its reply
    (r,) = records
    assert (r.status, r.request_id, r.model, r.stop_reason) == (200, "req_ok", MODEL, "end_turn")
    assert (r.input_tokens, r.output_tokens) == (10, 5)
    assert r.cost_usd == pytest.approx((10 * 2 + 5 * 10) / 1_000_000)
    assert r.latency_ms >= 0 and r.path == "/v1/messages" and not r.streamed


def test_silent_sdk_retries_show_up_as_separate_attempts():
    replay = Replay((529, OVERLOADED, {"request-id": "req_1", "retry-after": "0"}), ok())
    client, records = traced(replay)
    token = trace_id_var.set("t-1")
    try:
        ask(client)  # succeeds: the caller never sees the 529
    finally:
        trace_id_var.reset(token)
    assert [(r.status, r.error_type) for r in records] == [
        (529, "overloaded_error"),
        (200, None),
    ]
    assert [r.request_id for r in records] == ["req_1", "req_ok"]
    assert retried_traces(records) == 1


def test_prompt_and_reply_text_are_never_recorded(tmp_path):
    path = tmp_path / "usage.jsonl"
    client = instrument(
        anthropic.Anthropic(api_key="test-key"), JsonlSink(path), Replay(ok()).transport
    )
    ask(client, "SECRET-AD-TEXT VIN 2HGFC2F59JH000001")
    logged = path.read_text()
    assert "SECRET-AD-TEXT" not in logged and "2HGFC" not in logged
    assert "Honda" not in logged  # nor the reply
    assert json.loads(logged)["output_tokens"] == 5


def test_cache_tokens_are_recorded_and_priced():
    body = OK | {
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_creation_input_tokens": 1000,
            "cache_read_input_tokens": 4000,
        }
    }
    client, records = traced(Replay(ok(body)))
    ask(client)
    r = records[0]
    assert (r.cache_write_tokens, r.cache_read_tokens) == (1000, 4000)
    assert r.cost_usd > (10 * 2 + 5 * 10) / 1_000_000  # cache tokens aren't free


def test_one_hour_cache_writes_are_logged_at_their_higher_price():
    from pricing import tokens_cost

    usage = {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 1000}
    one_hour = usage | {
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 1000}
    }
    client, records = traced(Replay(ok(OK | {"usage": one_hour}), ok(OK | {"usage": usage})))
    ask(client)
    ask(client)
    hour, five = records
    assert hour.cache_write_tokens == five.cache_write_tokens == 1000  # same record shape
    assert hour.cost_usd == pytest.approx(tokens_cost(MODEL, 0, 0, 1000, ttl="1h"))
    assert five.cost_usd == pytest.approx(tokens_cost(MODEL, 0, 0, 1000))
    assert hour.cost_usd > five.cost_usd


def test_fast_mode_calls_are_logged_at_fast_mode_prices():
    from pricing import tokens_cost

    usage = {"input_tokens": 1000, "output_tokens": 100, "speed": "fast"}
    client, records = traced(Replay(ok(OK | {"model": "claude-opus-5-5", "usage": usage})))
    ask(client)
    fast = tokens_cost("claude-opus-5-5", 1000, 100, speed="fast")
    assert records[0].cost_usd == pytest.approx(fast)
    assert fast == pytest.approx(2 * tokens_cost("claude-opus-5-5", 1000, 100))


def test_count_tokens_is_traced_too():
    client, records = traced(Replay(ok({"input_tokens": 42})))
    client.messages.count_tokens(model=MODEL, messages=[{"role": "user", "content": "hi"}])
    assert records[0].path == "/v1/messages/count_tokens" and records[0].cost_usd == 0


def test_other_paths_are_not_recorded():
    response = httpx2.Response(200, json={}, request=httpx2.Request("GET", "https://x/v1/models"))
    assert record_from_response(response, 1.0) is None


def test_unknown_model_costs_zero_instead_of_breaking_the_call(caplog):
    client, records = traced(Replay(ok(OK | {"model": "claude-future-9"})))
    ask(client)
    assert records[0].cost_usd == 0 and records[0].model == "claude-future-9"
    assert "no price on file" in caplog.text


def test_a_broken_sink_never_breaks_the_call(caplog):
    def broken(_):
        raise OSError("disk full")

    client = instrument(anthropic.Anthropic(api_key="test-key"), broken, Replay(ok()).transport)
    assert ask(client).stop_reason == "end_turn"
    assert "failed to record usage" in caplog.text


def test_non_json_error_body_is_recorded_without_a_type():
    client, records = traced(Replay((400, "<html>bad gateway</html>", {})), max_retries=0)
    with pytest.raises(anthropic.BadRequestError):
        ask(client)
    assert records[0].status == 400 and records[0].error_type is None


SSE_BODY = "".join(
    f"event: {name}\ndata: {json.dumps(data)}\n\n"
    for name, data in [
        ("message_start", {"type": "message_start", "message": OK | {"content": []}}),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "Hi"},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 7},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
)


def test_streams_are_recorded_without_consuming_them():
    replay = Replay((200, SSE_BODY, {"content-type": "text/event-stream", "request-id": "req_s"}))
    client, records = traced(replay)
    with client.messages.stream(
        model=MODEL, max_tokens=100, messages=[{"role": "user", "content": "hi"}]
    ) as stream:
        assert "".join(stream.text_stream) == "Hi"  # the hook left the stream intact
    (r,) = records
    assert r.streamed and r.request_id == "req_s" and r.output_tokens == 0


# --- structured logs and trace ids ----------------------------------------------------


def test_json_formatter_includes_trace_id_and_extra_fields():
    out = io.StringIO()
    handler = logging.StreamHandler(out)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("test_day24_json")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    token = trace_id_var.set("abc")
    try:
        logger.info("done %s", "now", extra={"latency_ms": 12.5})
        try:
            raise RuntimeError("boom")
        except RuntimeError:
            logger.exception("failed")
    finally:
        trace_id_var.reset(token)
        logger.removeHandler(handler)
    first, second = (json.loads(line) for line in out.getvalue().splitlines())
    assert first["msg"] == "done now" and first["latency_ms"] == 12.5
    assert (
        first["trace_id"] == "abc" and first["level"] == "INFO" and first["ts"].endswith("+00:00")
    )
    assert "RuntimeError: boom" in second["exc"]


def test_extra_fields_cannot_overwrite_core_fields():
    rec = logging.makeLogRecord({"msg": "hi", "levelname": "INFO", "level": "fake", "ts": "x"})
    entry = json.loads(JsonFormatter().format(rec))
    assert entry["level"] == "INFO" and entry["extra_level"] == "fake"
    assert entry["ts"] != "x" and entry["extra_ts"] == "x"


def test_json_formatter_drops_uvicorns_colour_codes():
    rec = logging.makeLogRecord({"msg": "started", "color_message": "\x1b[36mstarted\x1b[0m"})
    assert "color_message" not in json.loads(JsonFormatter().format(rec))


@pytest.mark.parametrize("header", [None, "", "x" * 65, "has space", "a\nb", "ünïcode"])
def test_unsafe_or_missing_request_ids_are_replaced(header):
    trace_id = trace_id_from(header)
    assert trace_id != header and len(trace_id) == 32


def test_safe_request_ids_are_kept():
    assert trace_id_from("checkout-42.retry_1") == "checkout-42.retry_1"


def app_with(replay, tmp_path):
    path = tmp_path / "usage.jsonl"
    factory = lambda: anthropic.Anthropic(api_key="test-key", max_retries=2)  # noqa: E731
    app = create_traced_app(JsonlSink(path), factory, replay.transport)
    return TestClient(app), path


def test_one_trace_id_ties_the_request_to_its_model_calls(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="ai_master")
    replay = Replay((529, OVERLOADED, {"retry-after": "0"}), ok())
    http, path = app_with(replay, tmp_path)
    response = http.post("/v1/summarise", json={"ad": SAMPLE_AD}, headers={"X-Request-ID": "abc"})
    assert response.status_code == 200 and response.headers["x-request-id"] == "abc"
    assert [r.trace_id for r in load_records(path)] == ["abc", "abc"]  # both attempts
    access = [r for r in caplog.records if r.getMessage() == "request"]
    assert access[-1].trace_id == "abc" and access[-1].status == 200


def test_a_trace_id_is_generated_when_the_caller_sends_none(tmp_path):
    http, path = app_with(Replay(ok()), tmp_path)
    response = http.post("/v1/summarise", json={"ad": SAMPLE_AD})
    generated = response.headers["x-request-id"]
    assert len(generated) == 32 and load_records(path)[0].trace_id == generated


def test_trace_id_does_not_leak_between_requests(tmp_path):
    http, path = app_with(Replay(ok(), ok()), tmp_path)
    http.post("/v1/summarise", json={"ad": SAMPLE_AD}, headers={"X-Request-ID": "first"})
    http.post("/v1/summarise", json={"ad": SAMPLE_AD})
    first, second = load_records(path)
    assert first.trace_id == "first" and second.trace_id not in (None, "first")
    assert trace_id_var.get() is None


def test_requests_without_model_calls_are_traced_too(caplog):
    caplog.set_level(logging.INFO, logger="ai_master")
    app = create_traced_app(lambda _: None, lambda: None)  # healthz never builds a client
    response = TestClient(app).get("/healthz", headers={"X-Request-ID": "lb-1"})
    assert response.headers["x-request-id"] == "lb-1"
    assert any(getattr(r, "path", None) == "/healthz" for r in caplog.records)


def test_unhandled_errors_are_logged_with_their_trace_id(caplog):
    from fastapi import FastAPI

    app = FastAPI()

    @app.get("/boom")
    def boom():
        raise RuntimeError("kaboom")

    add_request_tracing(app)
    with pytest.raises(RuntimeError):
        TestClient(app).get("/boom", headers={"X-Request-ID": "t-9"})
    assert any(r.getMessage() == "unhandled error" for r in caplog.records)


# --- the dashboard --------------------------------------------------------------------


def test_jsonl_round_trip_and_concurrent_writes(tmp_path):
    sink = JsonlSink(tmp_path / "deep" / "usage.jsonl")  # creates missing folders

    def write(n):
        for i in range(50):
            sink(record(request_id=f"{n}-{i}"))

    threads = [threading.Thread(target=write, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(load_records(sink.path)) == 400  # no interleaved half-lines


def test_load_records_reports_the_bad_line(tmp_path):
    path = tmp_path / "usage.jsonl"
    path.write_text(json.dumps(d24.asdict(record())) + '\n\n{"ts": "x"}\n')  # missing fields
    with pytest.raises(ValueError, match="usage.jsonl:3"):
        load_records(path)
    path.write_text('{"ts": "x"}\n')
    with pytest.raises(ValueError, match="usage.jsonl:1"):
        load_records(path)


def test_newer_logs_with_extra_fields_still_load(tmp_path, caplog):
    path = tmp_path / "usage.jsonl"
    row = d24.asdict(record()) | {"region": "us-east", "cost_cad": 0.01}
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    assert len(load_records(path)) == 2
    warnings = [r for r in caplog.records if r.getMessage() == "ignored unknown usage fields"]
    assert len(warnings) == 1 and warnings[0].fields == ["cost_cad", "region"]


def test_a_line_that_is_not_an_object_is_rejected(tmp_path):
    path = tmp_path / "usage.jsonl"
    path.write_text("[1, 2]\n")
    with pytest.raises(ValueError, match="usage.jsonl:1: bad usage record"):
        load_records(path)


def test_percentile_is_nearest_rank():
    values = list(range(1, 101))
    assert (percentile(values, 50), percentile(values, 95), percentile(values, 100)) == (
        50,
        95,
        100,
    )
    assert percentile([7.0], 95) == 7.0
    with pytest.raises(ValueError):
        percentile([], 50)
    assert percentile(values, 0) == 1  # the minimum


@pytest.mark.parametrize("p", [-1, 100.5, 150, float("nan")])
def test_percentile_rejects_out_of_range(p):
    with pytest.raises(ValueError, match="0-100"):
        percentile([1.0, 2.0], p)


def test_stats_error_rate_and_cache_share():
    s = stats(
        [
            record(input_tokens=100, cache_read_tokens=300, cost_usd=0.01),
            record(status=529, latency_ms=900.0),
        ]
    )
    assert (s.calls, s.errors, s.error_rate) == (2, 1, 0.5)
    assert s.cache_hit_share == 0.75 and s.p95_ms == 900.0
    assert stats([]).error_rate == 0 and stats([]).cache_hit_share == 0


def test_dashboard_shows_groups_retries_and_stream_caveat():
    records = [
        record(trace_id="a", status=529),
        record(trace_id="a", model=MODEL, output_tokens=5, cost_usd=0.001),
        record(ts="2026-12-18T09:00:00+00:00", trace_id="b", streamed=True),
    ]
    text = render_dashboard(records)
    for expected in ["all", "2026-12-17", "2026-12-18", MODEL, "529", "33%"]:
        assert expected in text
    assert "retry succeeded: 1" in text and "1 streamed call(s)" in text
    assert render_dashboard([]) == "No model calls recorded yet."


def test_retried_traces_ignores_failures_that_never_recovered():
    assert retried_traces([record(trace_id="x", status=529), record(trace_id="x", status=529)]) == 0
    assert retried_traces([record(status=529), record()]) == 0  # no trace id: can't tell


# --- demo and CLI ---------------------------------------------------------------------


def test_demo_records_two_requests_and_prints_the_dashboard(tmp_path, capsys):
    factory = lambda: anthropic.Anthropic(api_key="test-key")  # noqa: E731
    records = demo(factory, tmp_path / "u.jsonl", Replay(ok(), ok()).transport)
    out = capsys.readouterr().out
    assert [r.trace_id for r in records] == ["demo-1", "demo-2"]
    assert "X-Request-ID: demo-1" in out and '"msg": "request"' in out and "all" in out
    assert not d24.log.handlers  # the demo removed its handler


def test_report_reads_the_usage_log(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(d24, "USAGE_LOG", tmp_path / "usage.jsonl")
    d24.main(["--report"])
    assert "No log yet." in capsys.readouterr().out
    JsonlSink(d24.USAGE_LOG)(record(model=MODEL))
    d24.main(["--report"])
    assert MODEL in capsys.readouterr().out


def test_torn_lines_are_skipped_not_fatal(tmp_path, caplog):
    # A crash mid-append leaves half a line; keep every complete record around it.
    path = tmp_path / "usage.jsonl"
    good = json.dumps(d24.asdict(record()))
    path.write_text(f"{good}\n{good[:40]}\n{good}\n{good[:25]}", encoding="utf-8")
    assert len(load_records(path)) == 2
    (warning,) = [r for r in caplog.records if r.getMessage() == "skipped torn log lines"]
    assert warning.lines == 2


def test_the_sink_never_glues_a_record_onto_a_torn_line(tmp_path):
    path = tmp_path / "usage.jsonl"
    good = json.dumps(d24.asdict(record()))
    path.write_text(good + "\n" + good[:30], encoding="utf-8")  # crashed mid-write
    d24.JsonlSink(path)(record())
    assert len(load_records(path)) == 2  # the old record and the new one, both intact


@pytest.mark.parametrize(
    ("field", "value"), [("input_tokens", "12"), ("cost_usd", None), ("status", True)]
)
def test_non_numeric_counts_are_rejected_at_load(field, value, tmp_path):
    path = tmp_path / "usage.jsonl"
    path.write_text(json.dumps(d24.asdict(record()) | {field: value}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=f"usage.jsonl:1: bad usage record.*{field}"):
        load_records(path)
