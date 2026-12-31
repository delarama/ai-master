from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock

import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient
from sdk_fake import fake_client

from day19_regression_evals import PROMPTS, summary_request
from day22_fastapi_endpoint import SAMPLE_AD
from day23_sse_streaming import Event, create_app, demo, frames, parse_sse, sse

URL = "https://api.anthropic.com/v1/messages"
USAGE = SimpleNamespace(input_tokens=120, output_tokens=30)
STREAM_PATH = "/v1/summarise/stream"


def final(stop_reason="end_turn"):
    return SimpleNamespace(stop_reason=stop_reason, usage=USAGE)


def streaming_client(chunks=("2018 Honda", " Civic, $17,500"), stop_reason="end_turn"):
    client = fake_client()
    stream = MagicMock()
    stream.text_stream = iter(chunks)
    stream.get_final_message.return_value = final(stop_reason)
    client.messages.stream.return_value.__enter__.return_value = stream
    return client


def post(client, body=None, api_key="", headers=None):
    http = TestClient(create_app(lambda: client, api_key=api_key), raise_server_exceptions=False)
    body = {"ad": SAMPLE_AD} if body is None else body
    with http.stream("POST", STREAM_PATH, json=body, headers=headers) as r:
        r.read()  # keep the body so tests can check r.text after the stream closes
    return r, list(parse_sse(r.text.splitlines()))


def status_error(cls, status, headers=None):
    response = httpx2.Response(status, headers=headers or {}, request=httpx2.Request("POST", URL))
    return cls("boom sk-ant-secret", response=response, body=None)


# --- wire format ------------------------------------------------------------------------


def test_sse_frame_format():
    assert sse("delta", {"text": "hi"}, id=3) == 'event: delta\nid: 3\ndata: {"text": "hi"}\n\n'
    assert sse("done", {}) == "event: done\ndata: {}\n\n"


def test_model_text_with_blank_lines_cannot_end_an_event_early():
    frame = sse("delta", {"text": "line one\n\nevent: done\ndata: {}"})
    assert frame.count("\n\n") == 1  # only the real terminator
    (event,) = parse_sse(frame.splitlines(keepends=True))
    assert event.data["text"] == "line one\n\nevent: done\ndata: {}"


@pytest.mark.parametrize("name", ["", "a\nb", "a\rb"])
def test_sse_rejects_bad_event_names(name):
    with pytest.raises(ValueError):
        sse(name, {})


def test_parse_sse_follows_the_spec():
    lines = [
        ": keep-alive comment",
        "event: delta",
        "id: 7",
        'data: {"text":',  # multi-line data joins with "\n"
        'data: "hi"}',
        "",
        "data:[1, 2]",  # no space after the colon; default event name
        "\r",  # CRLF line endings count as blank lines
        "event: lonely",  # an event with no data never fires
        "",
        "event: cut-off",
        'data: {"never": "dispatched"}',  # no blank line: stream ended mid-event
    ]
    assert list(parse_sse(lines)) == [
        Event("delta", {"text": "hi"}, "7"),
        Event("message", [1, 2], "7"),  # the last id carries over, as the spec says
    ]


def test_parse_sse_keeps_the_last_event_id_for_reconnects():
    lines = [
        "id: 4",
        "data: 1",
        "",
        "data: 2",
        "",
        "id: bad\0id",
        "data: 3",
        "",
        "id:",
        "data: 4",
        "",
    ]
    assert [e.id for e in parse_sse(lines)] == ["4", "4", "4", ""]  # NUL ignored; empty resets


def test_round_trip():
    frames_ = [sse("delta", {"text": t}, id=i) for i, t in enumerate(["a", "b"], 1)]
    events = list(parse_sse("".join(frames_).splitlines()))
    assert [e.data["text"] for e in events] == ["a", "b"] and events[1].id == "2"


# --- the endpoint -----------------------------------------------------------------------


def test_streams_deltas_then_done_with_usage_and_cost():
    client = streaming_client()
    response, events = post(client)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert [e.event for e in events] == ["delta", "delta", "done"]
    assert "".join(e.data["text"] for e in events[:-1]) == "2018 Honda Civic, $17,500"
    assert [e.id for e in events] == ["1", "2", "2"]  # done carries the last delta's id
    done = events[-1].data
    assert done["complete"] is True and done["warning"] is None
    assert done["usage"] == {"input_tokens": 120, "output_tokens": 30}
    assert done["cost_usd"] == pytest.approx((120 * 2 + 30 * 10) / 1_000_000)


def test_sends_the_same_request_as_the_non_streaming_endpoint():
    client = streaming_client()
    post(client)
    assert client.messages.stream.call_args.kwargs == summary_request(PROMPTS["v2"], SAMPLE_AD)


def test_upstream_stream_is_closed_after_a_normal_finish():
    client = streaming_client()
    post(client)
    client.messages.stream.return_value.__exit__.assert_called_once()


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_cut_off_answer_ends_with_done_but_not_complete(stop_reason):
    _, events = post(streaming_client(["2018 Hon"], stop_reason))
    done = events[-1]
    assert done.event == "done" and done.data["complete"] is False
    assert done.data["warning"] and done.data["stop_reason"] == stop_reason


@pytest.mark.parametrize("body", [{}, {"ad": "short"}, {"ad": " " * 40}])
def test_bad_body_is_422_before_any_stream_opens(body):
    client = streaming_client()
    response, _ = post(client, body)
    assert response.status_code == 422
    client.messages.stream.assert_not_called()


def test_api_key_is_enforced_like_day_22():
    client = streaming_client()
    assert post(client, api_key="k")[0].status_code == 401
    assert post(client, api_key="k", headers={"X-API-Key": "k"})[0].status_code == 200
    assert client.messages.stream.call_count == 1


@pytest.mark.parametrize(
    ("exc", "status", "retry_after"),
    [
        (status_error(anthropic.RateLimitError, 429, {"retry-after": "12"}), 429, "12"),
        (status_error(anthropic.AuthenticationError, 401), 500, None),
        (anthropic.APIConnectionError(request=httpx2.Request("POST", URL)), 503, "5"),
    ],
)
def test_errors_opening_the_stream_are_real_http_statuses(exc, status, retry_after):
    client = streaming_client()
    client.messages.stream.return_value.__enter__.side_effect = exc
    response, events = post(client)
    assert response.status_code == status  # not a 200 with an error event inside
    assert response.headers.get("retry-after") == retry_after
    assert events == []
    assert "sk-ant" not in response.text and "boom" not in response.text


def failing_after(first, exc):
    yield first
    raise exc


def test_upstream_error_mid_stream_becomes_an_error_event():
    exc = status_error(anthropic.InternalServerError, 529)
    response, events = post(streaming_client(failing_after("2018 Hon", exc)))
    assert response.status_code == 200  # already sent before the failure
    assert [e.event for e in events] == ["delta", "error"]
    assert events[-1].data == {"status": 503, "detail": "Model service unavailable; retry later."}
    assert "sk-ant" not in response.text


def test_unexpected_error_mid_stream_is_reported_without_details(caplog):
    client = streaming_client(failing_after("2018", RuntimeError("secret internals")))
    response, events = post(client)
    assert events[-1] == Event("error", {"status": 500, "detail": "Stream interrupted."}, "1")
    assert "secret internals" not in response.text
    assert "stream failed" in caplog.text  # logged for us, hidden from the caller
    client.messages.stream.return_value.__exit__.assert_called_once()


def test_a_failure_building_the_done_event_still_ends_with_an_error(monkeypatch):
    def no_price(*_):
        raise ValueError("No price on file")

    monkeypatch.setattr("day23_sse_streaming.usage_cost", no_price)
    client = streaming_client()
    _, events = post(client)
    assert [e.event for e in events] == ["delta", "delta", "error"]  # never a silent end
    assert events[-1].data == {"status": 500, "detail": "Stream interrupted."}
    client.messages.stream.return_value.__exit__.assert_called_once()


def test_caller_hanging_up_closes_the_upstream_stream():
    upstream = MagicMock()
    stack = ExitStack()
    stack.enter_context(upstream)
    stream = SimpleNamespace(text_stream=iter(["a", "b", "c"]), get_final_message=final)
    gen = frames(stream, stack)
    assert next(gen).startswith("event: delta")
    upstream.__exit__.assert_not_called()
    gen.close()  # what Starlette does when the client disconnects
    upstream.__exit__.assert_called_once()  # stop paying for tokens nobody reads


def test_missing_server_key_is_a_500_before_streaming(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("common.load_dotenv", lambda: None)
    http = TestClient(create_app(api_key=""))
    response = http.post(STREAM_PATH, json={"ad": SAMPLE_AD})
    assert response.status_code == 500
    assert response.json() == {"detail": "Server misconfigured."}


def test_day_22_routes_still_work_on_the_same_app():
    paths = TestClient(create_app(lambda: fake_client(), api_key="")).get("/openapi.json")
    assert {"/v1/summarise", "/v1/listing", "/v1/summarise/stream", "/healthz"} <= set(
        paths.json()["paths"]
    )


def test_demo_streams_and_prints(capsys):
    events = demo(lambda: streaming_client())
    out = capsys.readouterr().out
    assert "200 text/event-stream" in out and "2018 Honda Civic, $17,500" in out
    assert events[-1].event == "done"


def test_parse_sse_keeps_non_json_data_as_text_instead_of_crashing():
    lines = ["data: hello", "", "event: done", 'data: {"complete": true}', ""]
    assert [(e.event, e.data) for e in parse_sse(lines)] == [
        ("message", "hello"),
        ("done", {"complete": True}),
    ]


@pytest.mark.parametrize("chunks", [(), ("", "  \n")])
def test_an_empty_summary_is_not_reported_as_complete(chunks):
    # Day 22 answers an empty summary with a 502; the stream must agree it failed.
    _, events = post(streaming_client(chunks=chunks))
    done = events[-1]
    assert done.event == "done"
    assert done.data["complete"] is False
    assert done.data["warning"] == "Model returned an empty summary."


def test_parse_sse_ignores_a_leading_bom_and_defaults_an_empty_event_name():
    from day23_sse_streaming import parse_sse

    lines = ["\ufeffevent: delta\n", 'data: {"text": "hi"}\n', "\n", "event:\n", "data: x\n", "\n"]
    first, second = parse_sse(lines)
    assert (first.event, first.data) == ("delta", {"text": "hi"})  # not "\ufeffevent"
    assert (second.event, second.data) == ("message", "x")
