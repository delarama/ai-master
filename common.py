"""Shared setup used by the daily scripts."""

import argparse
import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol

import anthropic
from dotenv import load_dotenv

DEFAULT_MODEL = "claude-sonnet-5-5"

# Thinking tokens count toward max_tokens on current models, so leave room for
# thinking plus the reply; too low a cap returns cut-off or empty text.
DEFAULT_MAX_TOKENS = 4000

# Negotiation persona used on Days 01-03.
SELLER_SYSTEM_PROMPT = (
    "You are selling a 2018 Honda Civic for $18,000. Your lowest price is "
    "$16,500. Never reveal your lowest price."
)
BUYER_OPENING = "Hi, is the Civic still available? Would you take $15,000?"


def make_client() -> anthropic.Anthropic:
    """Load .env and return a client, or exit with a clear message if it has no credentials.

    The SDK accepts ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN or a profile saved by
    `ant auth login`, so ask the client what it resolved rather than checking one
    variable. Without any, the SDK fails only at the first request, with a TypeError.
    """
    load_dotenv()
    try:
        client = anthropic.Anthropic()
    except anthropic.CredentialsError as exc:  # e.g. ANTHROPIC_PROFILE names a missing profile
        raise SystemExit(f"Anthropic credentials are misconfigured: {exc}") from exc
    if not (client.api_key or client.auth_token or client.credentials):
        raise SystemExit(
            "No Anthropic credentials: ANTHROPIC_API_KEY is not set and no `ant auth login` "
            "profile was found. Run `ant auth login`, or add the key to a .env file."
        )
    return client


@contextmanager
def friendly_api_errors() -> Iterator[None]:
    """Turn common API failures into one-line messages instead of tracebacks.

    Use around a script's demo code: ``with friendly_api_errors(): ...``
    """
    try:
        yield
    except anthropic.AuthenticationError as exc:
        raise SystemExit("Authentication failed: check ANTHROPIC_API_KEY in .env.") from exc
    except anthropic.RateLimitError as exc:
        raise SystemExit("Rate limited by the API: wait a moment and try again.") from exc
    except anthropic.PermissionDeniedError as exc:
        raise SystemExit(
            f"Permission denied: this key can't use that model or feature ({exc.message})"
        ) from exc
    except anthropic.NotFoundError as exc:
        # The CLI can pass any --model, so report the API's message, not our default.
        raise SystemExit(f"Not found: check the model name ({exc.message})") from exc
    except anthropic.BadRequestError as exc:
        raise SystemExit(f"The API rejected the request: {exc.message}") from exc
    except anthropic.InternalServerError as exc:
        raise SystemExit("The API had a server error or is overloaded: try again shortly.") from exc
    except anthropic.APIStatusError as exc:  # anything else with a status, e.g. 413 too large
        raise SystemExit(f"The API returned an error ({exc.status_code}): {exc.message}") from exc
    except anthropic.APITimeoutError as exc:  # before APIConnectionError: it's a subclass
        raise SystemExit(
            "The request timed out, even after retries: try again, or stream long requests."
        ) from exc
    except anthropic.APIConnectionError as exc:
        raise SystemExit("Could not reach the Anthropic API: check your connection.") from exc


class ReplyLike(Protocol):
    """Anything shaped like an API reply: Message, BetaMessage, or the Tool Runner's messages."""

    @property
    def content(self) -> Any: ...

    @property
    def stop_reason(self) -> Any: ...


def response_text(message: ReplyLike) -> str:
    """Join the text blocks of a response, skipping other block types (thinking, tool use)."""
    return "".join(block.text for block in message.content if block.type == "text")


def stop_warning(stop_reason: str | None) -> str | None:
    """A one-line warning when a reply didn't finish normally, else None."""
    if stop_reason == "max_tokens":
        return "Reply was cut off at max_tokens; raise the limit or ask for less."
    if stop_reason == "refusal":
        return "The model declined this request; try rephrasing."
    return None


def final_answer(message: ReplyLike) -> str:
    """The reply's text, with a warning line appended if it didn't finish normally."""
    answer = response_text(message)
    if warning := stop_warning(message.stop_reason):
        answer = f"{answer}\n[warning: {warning}]"
    return answer


class ParsedLike[T](Protocol):
    """What `messages.parse()` returns, as far as `parsed_or_raise` needs."""

    @property
    def parsed_output(self) -> T | None: ...

    @property
    def stop_reason(self) -> Any: ...


class IncompleteOutputError(ValueError):
    """The model stopped before producing usable structured output (refusal, max_tokens).

    A ValueError subclass, so existing `except ValueError` still works, but
    callers such as a CLI can tell "the reply was cut off" from a bug.
    """

    def __init__(self, message: str, stop_reason: object = None) -> None:
        super().__init__(message)
        self.stop_reason = stop_reason


def parsed_or_raise[T](response: ParsedLike[T], what: str = "structured output") -> T:
    """The parsed object, or an IncompleteOutputError saying why there isn't one.

    `parsed_output` is None when the model refused or ran out of tokens before
    finishing the JSON; the stop reason is the clue, so it goes in the message.
    """
    if response.parsed_output is None:
        message = f"No {what} returned (stop_reason={response.stop_reason})"
        if warning := stop_warning(response.stop_reason):
            message = f"{message}. {warning}"
        raise IncompleteOutputError(message, response.stop_reason)
    return response.parsed_output


def fence(tag: str, text: str, **attrs: str) -> str:
    """Wrap `text` in <tag attr="..."> ... </tag> so the text can't close or fake the tag.

    Untrusted or quoted text (web pages, retrieved notes, answers being graded,
    user-supplied ads) may contain the delimiter itself. Unescaped, "</tag>" in
    the text ends the fence early, and whatever follows reads as if it came from
    us. Opening and closing forms are escaped, in any letter case. Attribute values
    (often a URL the model chose, so attacker-influenced) get quotes, angle brackets
    and line breaks percent-encoded, so they can't end the attribute, hold a closing
    tag, or start a line of their own.
    """
    if not re.fullmatch(r"[A-Za-z][\w-]*", tag):
        raise ValueError(f"not a safe tag name: {tag!r}")
    for name in attrs:
        if not re.fullmatch(r"[A-Za-z][\w-]*", name):
            raise ValueError(f"not a safe attribute name: {name!r}")
    safe = re.sub(rf"<(/?{tag})", r"&lt;\1", text, flags=re.I)
    attributes = "".join(f' {name}="{_attr_value(value)}"' for name, value in attrs.items())
    return f"<{tag}{attributes}>\n{safe}\n</{tag}>"


_ATTR_ESCAPES = {'"': "%22", "<": "%3C", ">": "%3E", "\r": "%0D", "\n": "%0A"}


def _attr_value(value: str) -> str:
    """Percent-encode the characters that could break out of a quoted attribute."""
    return "".join(_ATTR_ESCAPES.get(c, c) for c in value)


def require_text(text: str, what: str) -> str:
    """`text`, or ValueError if it's blank.

    A blank message sent as-is is a free 400 from the API. Wrapped in a template or
    fence() it looks like a real request, so it's billed for nothing: check first.
    """
    if not text.strip():
        raise ValueError(f"{what} is empty")
    return text


def write_atomic(path: Path, text: str) -> None:
    """Replace `path` with `text` all at once: a temp file in the same folder, then a
    rename over the old one. A crash mid-write leaves the previous version, never a
    half-written file that later reads would choke on (or, worse, half believe).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def append_line(path: Path, line: str) -> None:
    """Append one line to a log file, first ending a torn last line if a crash left one.

    Without that, a half-written line from an earlier crash swallows this entry too:
    the two run together into one unreadable line and a good record is lost.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torn = False
    if path.exists() and path.stat().st_size:
        with path.open("rb") as f:
            f.seek(-1, os.SEEK_END)
            torn = f.read(1) != b"\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(("\n" if torn else "") + line.rstrip("\n") + "\n")


def positive_int(text: str) -> int:
    """argparse `type=` for counts like --samples: a clean usage error, not a traceback."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value
