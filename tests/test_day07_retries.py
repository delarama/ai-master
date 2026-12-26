from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from sdk_fake import fake_client

from day07_retries import backoff_delay, create_with_retry, is_retryable, retry_after_seconds

URL = "https://api.anthropic.com/v1/messages"
REQUEST = {"model": "claude-sonnet-5-5", "max_tokens": 10, "messages": []}


def status_error(cls, status, headers=None):
    response = httpx2.Response(status, headers=headers or {}, request=httpx2.Request("POST", URL))
    return cls("boom", response=response, body=None)


def connection_error():
    return anthropic.APIConnectionError(request=httpx2.Request("POST", URL))


OK = SimpleNamespace(content=[SimpleNamespace(type="text", text="ok")])


def client_with(*outcomes):
    client = fake_client()
    client.with_options.return_value = client  # keep the signature-checked fake
    client.messages.create.side_effect = list(outcomes)
    return client


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (status_error(anthropic.RateLimitError, 429), True),
        (status_error(anthropic.InternalServerError, 500), True),
        (status_error(anthropic.APIStatusError, 529), True),
        (connection_error(), True),
        (status_error(anthropic.BadRequestError, 400), False),
        (status_error(anthropic.AuthenticationError, 401), False),
        (ValueError("not an API error"), False),
        (status_error(anthropic.APIStatusError, 408), True),  # request timeout
        (status_error(anthropic.ConflictError, 409), True),  # the SDK retries these too
        # The API's own hint wins either way:
        (status_error(anthropic.BadRequestError, 400, {"x-should-retry": "true"}), True),
        (status_error(anthropic.InternalServerError, 500, {"x-should-retry": "false"}), False),
        (status_error(anthropic.RateLimitError, 429, {"x-should-retry": "maybe"}), True),
    ],
)
def test_is_retryable(exc, expected):
    assert is_retryable(exc) is expected


def test_retry_after_seconds_reads_header_and_ignores_junk():
    def limited(value):
        return status_error(anthropic.RateLimitError, 429, {"retry-after": value})

    assert retry_after_seconds(limited("7")) == 7
    assert retry_after_seconds(limited("soon")) is None
    for bad in ("inf", "nan", "-3"):  # inf would crash time.sleep(); the others mean nothing
        assert retry_after_seconds(limited(bad)) is None, bad
    assert retry_after_seconds(connection_error()) is None


def test_retry_after_ms_is_preferred_and_validated():
    def limited(headers):
        return status_error(anthropic.RateLimitError, 429, headers)

    assert retry_after_seconds(limited({"retry-after-ms": "1500", "retry-after": "2"})) == 1.5
    assert retry_after_seconds(limited({"retry-after-ms": "junk", "retry-after": "2"})) == 2
    assert retry_after_seconds(limited({"retry-after-ms": "-5"})) is None
    assert retry_after_seconds(limited({"retry-after-ms": "inf"})) is None


def test_backoff_doubles_caps_and_respects_retry_after():
    full = lambda: 1.0  # noqa: E731 - jitter at its maximum
    assert [backoff_delay(n, base=1, cap=30, rand=full) for n in (1, 2, 3, 6)] == [1, 2, 4, 30]
    assert backoff_delay(1, base=1, rand=lambda: 0.0) == 0  # jitter can go to zero...
    # ...but never below the server's retry-after
    assert backoff_delay(1, base=1, retry_after=5, rand=lambda: 0.0) == 5


def test_create_with_retry_recovers_after_transient_failures():
    rate_limited = status_error(anthropic.RateLimitError, 429, {"retry-after": "2"})
    client = client_with(rate_limited, connection_error(), OK)
    waits = []

    assert create_with_retry(client, sleep=waits.append, **REQUEST) is OK
    assert client.messages.create.call_count == 3
    assert waits[0] >= 2  # honoured retry-after
    client.with_options.assert_called_once_with(max_retries=0)


def test_create_with_retry_fails_fast_on_non_retryable_error():
    client = client_with(status_error(anthropic.BadRequestError, 400), OK)
    with pytest.raises(anthropic.BadRequestError):
        create_with_retry(client, sleep=lambda _: None, **REQUEST)
    assert client.messages.create.call_count == 1


def test_create_with_retry_gives_up_after_max_attempts():
    client = client_with(*[status_error(anthropic.InternalServerError, 500)] * 3)
    waits = []
    with pytest.raises(anthropic.InternalServerError):
        create_with_retry(client, max_attempts=3, sleep=waits.append, **REQUEST)
    assert client.messages.create.call_count == 3
    assert len(waits) == 2  # no sleep after the last attempt


def test_create_with_retry_fails_fast_when_server_asks_for_a_long_wait():
    client = client_with(status_error(anthropic.RateLimitError, 429, {"retry-after": "3600"}), OK)
    waits = []
    with pytest.raises(anthropic.RateLimitError):
        create_with_retry(client, sleep=waits.append, **REQUEST)
    assert waits == []  # didn't hang for an hour
    assert client.messages.create.call_count == 1


def test_create_with_retry_honours_a_short_retry_after():
    client = client_with(status_error(anthropic.RateLimitError, 429, {"retry-after": "7"}), OK)
    waits = []
    assert create_with_retry(client, sleep=waits.append, **REQUEST) is OK
    assert waits[0] >= 7


@pytest.mark.parametrize("attempts", [0, -1])
def test_max_attempts_below_one_is_a_clear_error_before_any_call(attempts):
    client = fake_client()
    with pytest.raises(ValueError, match="max_attempts must be at least 1"):
        create_with_retry(client, max_attempts=attempts, model="m", max_tokens=1, messages=[])
    client.with_options.assert_not_called()  # validated before any client is built
