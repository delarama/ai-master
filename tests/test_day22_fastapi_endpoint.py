from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sdk_fake import fake_client

import day22_fastapi_endpoint as d22
from day06_structured_output import CarListing
from day22_fastapi_endpoint import MAX_AD_CHARS, SAMPLE_AD, create_app, demo, translate

URL = "https://api.anthropic.com/v1/messages"
USAGE = SimpleNamespace(input_tokens=120, output_tokens=30)


def reply(text="2018 Honda Civic EX, 92,000 km, $17,500 OBO", stop_reason="end_turn"):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)], stop_reason=stop_reason, usage=USAGE
    )


def http_for(client, api_key=""):
    return TestClient(create_app(lambda: client, api_key=api_key), raise_server_exceptions=False)


def status_error(cls, status, headers=None):
    response = httpx2.Response(status, headers=headers or {}, request=httpx2.Request("POST", URL))
    return cls("boom sk-ant-secret", response=response, body=None)


# --- happy paths -------------------------------------------------------------------


def test_usage_shows_the_cache_tokens_the_cost_includes():
    from common import DEFAULT_MODEL
    from pricing import usage_cost

    client = fake_client()
    answer = reply()
    answer.usage = SimpleNamespace(
        input_tokens=20, output_tokens=30, cache_creation_input_tokens=0,
        cache_read_input_tokens=5000,
    )  # fmt: skip
    client.messages.create.return_value = answer
    body = http_for(client).post("/v1/summarise", json={"ad": SAMPLE_AD}).json()
    assert body["usage"]["cache_read_tokens"] == 5000
    assert body["cost_usd"] == pytest.approx(usage_cost(DEFAULT_MODEL, answer.usage), abs=1e-6)


def test_healthz_needs_no_key_and_no_model_call():
    client = fake_client()
    response = http_for(client, api_key="s3cret").get("/healthz")
    assert response.json() == {"status": "ok"}
    client.messages.create.assert_not_called()


def test_summarise_returns_summary_usage_and_cost():
    client = fake_client()
    client.messages.create.return_value = reply()
    response = http_for(client).post("/v1/summarise", json={"ad": SAMPLE_AD})
    assert response.status_code == 200
    body = response.json()
    assert body["summary"].startswith("2018 Honda Civic")
    assert body["usage"] == {
        "input_tokens": 120,
        "output_tokens": 30,
        "cache_write_tokens": 0,
        "cache_read_tokens": 0,
    }
    assert body["cost_usd"] == pytest.approx((120 * 2 + 30 * 10) / 1_000_000)
    sent = client.messages.create.call_args.kwargs["messages"][0]["content"]
    assert sent.startswith("<ad>") and SAMPLE_AD in sent  # fenced, as in Day 19


def test_ad_is_stripped_before_it_is_sent():
    client = fake_client()
    client.messages.create.return_value = reply()
    assert http_for(client).post("/v1/summarise", json={"ad": f"\n  {SAMPLE_AD}  \n"}).is_success
    sent = client.messages.create.call_args.kwargs["messages"][0]["content"]
    assert f">{SAMPLE_AD}<" in sent.replace("\n", "")


def test_listing_returns_parsed_fields_and_warnings():
    listing = CarListing(
        make="Honda",
        model="Civic",
        year=2018,
        price_usd=0,
        mileage_km=92000,
        features=[],
        red_flags=[],
    )
    client = fake_client()
    client.messages.parse.return_value = SimpleNamespace(
        parsed_output=listing, stop_reason="end_turn"
    )
    response = http_for(client).post("/v1/listing", json={"ad": SAMPLE_AD})
    assert response.status_code == 200
    assert response.json()["listing"]["model"] == "Civic"
    assert response.json()["warnings"]  # Day 06 flags a $0 price


# --- validation and auth -------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"ad": "short"},
        {"ad": "x" * (MAX_AD_CHARS + 1)},
        {"ad": 123},
        {"text": SAMPLE_AD},
        {"ad": " " * 50},  # whitespace-only would otherwise pass min_length
        {"ad": "\n\n  short  \n\n"},  # padding doesn't count toward the minimum
    ],
)
def test_bad_bodies_get_422_before_any_model_call(body):
    client = fake_client()
    response = http_for(client).post("/v1/summarise", json=body)
    assert response.status_code == 422
    client.messages.create.assert_not_called()


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": ""}])
def test_api_key_is_required_when_configured(headers):
    client = fake_client()
    response = http_for(client, api_key="s3cret").post(
        "/v1/summarise", json={"ad": SAMPLE_AD}, headers=headers
    )
    assert response.status_code == 401
    client.messages.create.assert_not_called()


def test_correct_api_key_is_accepted():
    client = fake_client()
    client.messages.create.return_value = reply()
    http = http_for(client, api_key="s3cret")
    assert (
        http.post(
            "/v1/summarise", json={"ad": SAMPLE_AD}, headers={"X-API-Key": "s3cret"}
        ).status_code
        == 200
    )


def test_api_key_defaults_to_the_environment(monkeypatch):
    monkeypatch.setenv("APP_API_KEY", "from-env")
    http = TestClient(create_app(lambda: fake_client()))
    assert http.post("/v1/summarise", json={"ad": SAMPLE_AD}).status_code == 401


# --- incomplete answers and upstream errors ------------------------------------------


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_incomplete_summary_is_422_not_a_half_answer(stop_reason):
    client = fake_client()
    client.messages.create.return_value = reply("2018 Hon", stop_reason)
    response = http_for(client).post("/v1/summarise", json={"ad": SAMPLE_AD})
    assert response.status_code == 422
    assert "summary" not in response.json()


@pytest.mark.parametrize("text", ["", "  \n "])
def test_empty_summary_is_502_not_an_empty_200(text):
    client = fake_client()
    client.messages.create.return_value = reply(text)
    response = http_for(client).post("/v1/summarise", json={"ad": SAMPLE_AD})
    assert response.status_code == 502
    assert response.json() == {"detail": "Model returned an empty summary."}


def test_unparsed_listing_is_422():
    client = fake_client()
    client.messages.parse.return_value = SimpleNamespace(parsed_output=None, stop_reason="refusal")
    response = http_for(client).post("/v1/listing", json={"ad": SAMPLE_AD})
    assert response.status_code == 422 and "refusal" in response.json()["detail"]


@pytest.mark.parametrize(
    ("exc", "status", "retry_after"),
    [
        (status_error(anthropic.RateLimitError, 429, {"retry-after": "12"}), 429, "12"),
        (status_error(anthropic.RateLimitError, 429), 429, "5"),
        (status_error(anthropic.InternalServerError, 500), 503, "5"),
        (status_error(anthropic.APIStatusError, 529), 503, "5"),
        (anthropic.APIConnectionError(request=httpx2.Request("POST", URL)), 503, "5"),
        (status_error(anthropic.AuthenticationError, 401), 500, None),
        (status_error(anthropic.BadRequestError, 400), 502, None),
    ],
)
def test_upstream_errors_map_to_honest_status_codes(exc, status, retry_after):
    client = fake_client()
    client.messages.create.side_effect = exc
    response = http_for(client).post("/v1/summarise", json={"ad": SAMPLE_AD})
    assert response.status_code == status
    assert response.headers.get("retry-after") == retry_after
    assert "sk-ant" not in response.text and "boom" not in response.text  # nothing upstream leaks


def test_upstream_errors_are_logged_for_the_operator_without_secrets(caplog):
    client = fake_client()
    client.messages.create.side_effect = status_error(anthropic.AuthenticationError, 401)
    http_for(client).post("/v1/summarise", json={"ad": SAMPLE_AD})
    (entry,) = [r for r in caplog.records if r.getMessage() == "upstream error"]
    assert entry.levelname == "ERROR" and entry.error == "AuthenticationError"
    assert entry.upstream_status == 401 and entry.status == 500
    assert "sk-ant" not in caplog.text and "boom" not in caplog.text


def test_transient_upstream_errors_are_warnings(caplog):
    client = fake_client()
    client.messages.create.side_effect = status_error(anthropic.RateLimitError, 429)
    http_for(client).post("/v1/summarise", json={"ad": SAMPLE_AD})
    (entry,) = [r for r in caplog.records if r.getMessage() == "upstream error"]
    assert entry.levelname == "WARNING" and entry.status == 429


def test_translate_hides_why_our_key_failed():
    assert (
        translate(status_error(anthropic.PermissionDeniedError, 403)).detail
        == "Server misconfigured."
    )


def test_missing_server_key_is_a_500_not_a_crash(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("common.load_dotenv", lambda: None)
    http = TestClient(create_app(api_key=""))  # raise_server_exceptions on: must be handled
    response = http.post("/v1/summarise", json={"ad": SAMPLE_AD})
    assert response.status_code == 500
    assert response.json() == {"detail": "Server misconfigured."}
    assert "ANTHROPIC_API_KEY" not in response.text


def test_missing_server_key_is_logged_with_the_reason(monkeypatch, caplog):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("common.load_dotenv", lambda: None)
    TestClient(create_app(api_key="")).post("/v1/summarise", json={"ad": SAMPLE_AD})
    (entry,) = [r for r in caplog.records if r.getMessage() == "cannot build model client"]
    assert "ANTHROPIC_API_KEY is not set" in entry.reason


def test_one_client_is_reused_across_requests():
    client = fake_client()
    client.messages.create.return_value = reply()
    calls = []
    http = TestClient(create_app(lambda: calls.append(1) or client, api_key=""))
    for _ in range(3):
        assert http.post("/v1/summarise", json={"ad": SAMPLE_AD}).is_success
    assert len(calls) == 1  # one connection pool, not a TLS handshake per request


def test_a_failed_client_build_is_retried_on_the_next_request(monkeypatch):
    monkeypatch.setattr("common.load_dotenv", lambda: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    http = TestClient(create_app(api_key=""))
    assert http.post("/v1/summarise", json={"ad": SAMPLE_AD}).status_code == 500
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")  # operator fixes the config
    client = fake_client()
    client.messages.create.return_value = reply()
    monkeypatch.setattr(d22.common, "make_client", lambda: client)
    response = http.post("/v1/summarise", json={"ad": SAMPLE_AD})
    assert response.status_code == 200  # the failure wasn't cached


def test_app_state_shares_the_key_check_and_client_with_later_days():
    client = fake_client()
    app = create_app(lambda: client, api_key="k")
    assert app.state.get_client() is client
    with pytest.raises(HTTPException):
        app.state.check_key("wrong")


# --- demo ----------------------------------------------------------------------------


def test_demo_runs_one_request_in_process():
    client = fake_client()
    client.messages.create.return_value = reply()
    assert demo(lambda: client)["status"] == 200


def test_openapi_documents_both_endpoints():
    paths = (
        TestClient(create_app(lambda: fake_client(), api_key=""))
        .get("/openapi.json")
        .json()["paths"]
    )
    assert {"/v1/summarise", "/v1/listing", "/healthz"} <= set(paths)
    assert d22.AdRequest.model_json_schema()["properties"]["ad"]["maxLength"] == MAX_AD_CHARS


def test_a_bad_body_is_422_even_when_the_server_key_is_missing(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("common.load_dotenv", lambda: None)
    http = TestClient(create_app(api_key=""))
    assert http.post("/v1/summarise", json={"ad": "short"}).status_code == 422
    assert http.post("/v1/listing", json={}).status_code == 422
