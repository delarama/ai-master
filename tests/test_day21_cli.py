import io
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import anthropic
import httpx2
import pytest
from sdk_fake import fake_client

from day06_structured_output import CarListing
from day17_rag_pipeline import QueryExpansion, RagAnswer
from day21_cli import (
    EXIT_ERROR,
    EXIT_INCOMPLETE,
    EXIT_OK,
    EXIT_USAGE,
    UsageError,
    build_parser,
    build_request,
    main,
    read_input,
)

USAGE = SimpleNamespace(input_tokens=1000, output_tokens=200)


def message(text="Hello.", stop_reason="end_turn"):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)], stop_reason=stop_reason, usage=USAGE
    )


class Tty(io.StringIO):
    def isatty(self):
        return True


def run(argv, client=None, stdin=""):
    out, err = io.StringIO(), io.StringIO()
    stdin_stream = stdin if isinstance(stdin, io.StringIO) else io.StringIO(stdin)
    factory = (lambda: client) if client is not None else None
    code = main(argv, factory, stdin_stream, out, err)
    return code, out.getvalue(), err.getvalue()


def client_saying(text="Hello.", stop_reason="end_turn"):
    client = fake_client()
    client.messages.create.return_value = message(text, stop_reason)
    return client


# --- input and request building ------------------------------------------------


def test_read_input_prefers_arguments_then_stdin():
    assert read_input(["hello", "there"], io.StringIO("ignored")) == "hello there"
    assert read_input([], io.StringIO("  from a pipe\n")) == "from a pipe"
    assert read_input(["-"], io.StringIO("dash means stdin")) == "dash means stdin"


@pytest.mark.parametrize(
    ("words", "stdin"), [([], Tty()), ([], io.StringIO("   ")), (["  "], io.StringIO())]
)
def test_read_input_rejects_missing_or_empty_prompts(words, stdin):
    with pytest.raises(UsageError):
        read_input(words, stdin)


def test_build_request_only_sends_what_was_asked_for():
    args = build_parser().parse_args(["ask", "hi"])
    assert build_request(args, "hi") == {
        "model": "claude-sonnet-5-5",
        "max_tokens": 4000,
        "messages": [{"role": "user", "content": "hi"}],
    }
    args = build_parser().parse_args(
        [
            "ask",
            "--system",
            "Be brief.",
            "--effort",
            "low",
            "--max-tokens",
            "50",
            "--model",
            "claude-haiku-5-5",
            "hi",
        ]
    )
    request = build_request(args, "hi")
    assert request["system"] == "Be brief." and request["output_config"] == {"effort": "low"}
    assert (request["model"], request["max_tokens"]) == ("claude-haiku-5-5", 50)
    assert "temperature" not in request


# --- ask -------------------------------------------------------------------------


def test_ask_prints_the_answer_on_stdout_only():
    client = client_saying("Caching reuses a prefix.")
    code, out, err = run(["ask", "what is caching?"], client)
    assert (code, out, err) == (EXIT_OK, "Caching reuses a prefix.\n", "")
    assert client.messages.create.call_args.kwargs["messages"][0]["content"] == "what is caching?"


def test_ask_reads_a_piped_prompt():
    client = client_saying()
    run(["ask", "--system", "Summarise."], client, stdin="a long document")
    kwargs = client.messages.create.call_args.kwargs
    assert kwargs["messages"][0]["content"] == "a long document"
    assert kwargs["system"] == "Summarise."


def test_ask_json_includes_usage_and_cost():
    code, out, _ = run(["ask", "--json", "hi"], client_saying("Hi!"))
    data = json.loads(out)
    assert code == EXIT_OK
    assert data["text"] == "Hi!" and data["stop_reason"] == "end_turn"
    assert data["usage"] == {
        "input_tokens": 1000,
        "output_tokens": 200,
        "cache_write_tokens": 0,
        "cache_read_tokens": 0,
    }
    assert data["cost_usd"] == pytest.approx((1000 * 2 + 200 * 10) / 1_000_000)  # Sonnet 5.5


def test_ask_dry_run_prints_the_request_and_needs_no_client():
    code, out, _ = run(["ask", "--dry-run", "--effort", "high", "hi"])  # no client at all
    assert code == EXIT_OK
    assert json.loads(out)["output_config"] == {"effort": "high"}


def test_ask_streams_text_as_it_arrives():
    client = fake_client()
    stream = MagicMock()
    stream.text_stream = iter(["Hel", "lo"])
    stream.get_final_message.return_value = message("Hello")
    client.messages.stream.return_value.__enter__.return_value = stream
    code, out, _ = run(["ask", "--stream", "hi"], client)
    assert (code, out) == (EXIT_OK, "Hello\n")
    client.messages.create.assert_not_called()


@pytest.mark.parametrize("as_json", [False, True])
def test_a_large_max_tokens_streams_quietly_instead_of_crashing(as_json):
    # The SDK raises ValueError for non-streaming requests above ~21K max_tokens.
    from day21_cli import NONSTREAMING_MAX_TOKENS

    client = fake_client()
    client.messages.create.side_effect = ValueError("Streaming is required")
    stream = MagicMock()
    stream.get_final_message.return_value = message("Long answer.")
    client.messages.stream.return_value.__enter__.return_value = stream
    argv = ["ask", "--max-tokens", str(NONSTREAMING_MAX_TOKENS + 1), "hi"]
    code, out, _ = run(argv + (["--json"] if as_json else []), client)
    assert code == EXIT_OK
    assert (json.loads(out)["text"] if as_json else out) == (
        "Long answer." if as_json else "Long answer.\n"
    )
    client.messages.create.assert_not_called()
    stream.text_stream.__iter__.assert_not_called()  # nothing printed as it arrived


def test_the_streaming_threshold_matches_the_sdk():
    import anthropic as sdk

    from day21_cli import NONSTREAMING_MAX_TOKENS

    client = sdk.Anthropic(api_key="x")
    client._calculate_nonstreaming_timeout(NONSTREAMING_MAX_TOKENS, None)  # allowed
    with pytest.raises(ValueError, match="Streaming is required"):
        client._calculate_nonstreaming_timeout(NONSTREAMING_MAX_TOKENS + 1, None)


@pytest.mark.parametrize(
    ("stop_reason", "warning"), [("max_tokens", "cut off"), ("refusal", "declined")]
)
def test_ask_exits_3_and_warns_on_stderr_when_incomplete(stop_reason, warning):
    code, out, err = run(["ask", "hi"], client_saying("partial", stop_reason))
    assert code == EXIT_INCOMPLETE
    assert out == "partial\n"  # whatever came back still goes to stdout
    assert warning in err


def test_ask_turns_api_errors_into_a_message_and_exit_1():
    client = fake_client()
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    client.messages.create.side_effect = anthropic.RateLimitError(
        "slow down", response=httpx2.Response(429, request=request), body=None
    )
    code, out, err = run(["ask", "hi"], client)
    assert (code, out) == (EXIT_ERROR, "")
    assert "Rate limited" in err


def test_missing_api_key_is_exit_1_with_a_message(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("common.load_dotenv", lambda: None)
    code, _, err = run(["ask", "hi"])  # default factory: the real make_client
    assert code == EXIT_ERROR and "ANTHROPIC_API_KEY" in err


# --- usage errors ------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["ask", "--model", "gpt-4", "hi"],
        ["ask", "--effort", "extreme", "hi"],
        ["ask", "--max-tokens", "0", "hi"],
        ["notes", "-k", "0", "q"],
        ["ask", "--stream", "--json", "hi"],
        ["unknown"],
    ],
)
def test_bad_arguments_exit_2_before_any_api_call(argv):
    with pytest.raises(SystemExit) as exit_info:
        run(argv, client=fake_client())
    assert exit_info.value.code == EXIT_USAGE


def test_no_prompt_at_a_terminal_is_a_usage_error():
    client = fake_client()
    code, out, err = run(["ask"], client, stdin=Tty())
    assert (code, out) == (EXIT_USAGE, "")
    assert "no prompt given" in err and err.startswith("usage:")
    client.messages.create.assert_not_called()


def test_version(capsys):
    with pytest.raises(SystemExit) as exit_info:
        build_parser().parse_args(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.startswith("ai 0.21")


# --- listing and notes ---------------------------------------------------------------

LISTING = CarListing(
    make="Honda", model="Civic", year=2018, price_usd=0, mileage_km=92000, features=[], red_flags=[]
)


def parse_client(*outputs):
    client = fake_client()
    client.messages.parse.side_effect = [
        SimpleNamespace(parsed_output=o, stop_reason="end_turn") for o in outputs
    ]
    return client


def test_listing_from_a_file_prints_json_and_warns_on_stderr(tmp_path):
    ad = tmp_path / "ad.txt"
    ad.write_text("2018 civic, 92k km")
    code, out, err = run(["listing", str(ad)], parse_client(LISTING))
    assert code == EXIT_OK
    assert json.loads(out)["model"] == "Civic"
    assert "warning:" in err  # a $0 price is flagged by Day 06's checks


def test_listing_reads_stdin_and_rejects_a_missing_file():
    client = parse_client(LISTING)
    code, out, _ = run(["listing"], client, stdin="2018 civic")
    assert code == EXIT_OK and json.loads(out)["year"] == 2018
    code, _, err = run(["listing", "no/such/ad.txt"], fake_client())
    assert code == EXIT_USAGE and "no such file" in err


@pytest.mark.parametrize(
    ("content", "message"),
    [(b"  \n", "is empty"), (b"\xff\xfe\x00binary", "can't read")],
)
def test_listing_rejects_empty_or_binary_files_before_any_api_call(tmp_path, content, message):
    ad = tmp_path / "ad.bin"
    ad.write_bytes(content)
    client = fake_client()
    code, _, err = run(["listing", str(ad)], client)
    assert code == EXIT_USAGE and message in err
    client.messages.parse.assert_not_called()


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_listing_cut_off_or_refused_exits_3_with_a_message(stop_reason):
    client = fake_client()
    client.messages.parse.return_value = SimpleNamespace(
        parsed_output=None, stop_reason=stop_reason
    )
    code, out, err = run(["listing"], client, stdin="2018 civic")
    assert code == EXIT_INCOMPLETE and out == ""
    assert f"stop_reason={stop_reason}" in err


def test_notes_answers_with_verified_sources():
    answer = RagAnswer(answerable=True, answer="Rank fusion.", sources=[])
    client = parse_client(QueryExpansion(queries=["reciprocal rank fusion"]), answer)
    code, out, _ = run(["notes", "what", "is", "RRF?"], client)
    assert code == EXIT_OK and out.startswith("Rank fusion.")


def test_notes_json_and_exit_3_when_the_notes_dont_cover_it():
    answer = RagAnswer(answerable=False, answer="The notes don't say.", sources=["notes/x.md#Nope"])
    code, out, err = run(
        ["notes", "--no-expand", "--json", "prompt caching TTL"], parse_client(answer)
    )
    data = json.loads(out)
    assert code == EXIT_INCOMPLETE
    assert data["answerable"] is False and data["unverified_sources"] == ["notes/x.md#Nope"]
    assert "wasn't shown" in err


def test_ask_json_cost_includes_cache_reads():
    client = fake_client()
    reply = message("Hi!")
    reply.usage = SimpleNamespace(
        input_tokens=10,
        output_tokens=0,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=100_000,
    )
    client.messages.create.return_value = reply
    data = json.loads(run(["ask", "--json", "hi"], client)[1])
    assert data["usage"]["cache_read_tokens"] == 100_000
    assert data["cost_usd"] == pytest.approx((10 * 2 + 100_000 * 0.10) / 1_000_000)


def test_a_blank_notes_question_is_a_usage_error_before_any_call():
    def factory():
        raise AssertionError("no client should be made")

    out, err = io.StringIO(), io.StringIO()
    code = main(["notes", "  ", ""], factory, io.StringIO(), out, err)
    assert code == EXIT_USAGE and "question is empty" in err.getvalue()
