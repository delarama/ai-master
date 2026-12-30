"""Day 21 — A command-line wrapper with argparse.

Track 4 is about shipping, and the smallest thing you can ship is a CLI. This
one puts three earlier days behind one command with subcommands:

    python day21_cli.py ask "Explain prompt caching in two sentences"
    echo "long text..." | python day21_cli.py ask --system "Summarise in one line"
    python day21_cli.py listing ad.txt            # Day 06: ad -> validated JSON
    python day21_cli.py notes "what is RRF?"      # Day 17: RAG over the notes

What makes it a *tool* rather than a script:

- **stdout is for results, stderr for everything else**, so `| jq` and `> out.json`
  get clean output while warnings still reach the terminal.
- **stdin works** (`-` or no prompt with piped input), so it composes with other tools.
- **Exit codes mean something**: 0 ok, 1 API or runtime error, 2 bad usage
  (argparse's own convention), 3 the answer was cut off or refused. Scripts can
  branch on them without parsing text.
- **`--json`** gives a stable, machine-readable shape including usage and cost.
- **`--dry-run`** prints the exact request without calling the API (no key
  needed), which is how you debug "why did it send that?".
- **Input is validated before any API call**: unknown models, bad effort
  levels and non-positive token limits are usage errors, not paid failures.
"""

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TextIO

import anthropic

import common
from common import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    friendly_api_errors,
    positive_int,
    response_text,
)
from pricing import PRICES, usage_cost

VERSION = "0.21.0"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_INCOMPLETE = 0, 1, 2, 3


class UsageError(Exception):
    """Bad input found after parsing (e.g. no prompt anywhere). Exits 2, like argparse."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai",
        description="Claude from the command line: ask, extract listings, search the notes.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    ask = sub.add_parser("ask", help="ask Claude anything")
    ask.add_argument("prompt", nargs="*", help="the prompt; omit or use '-' to read stdin")
    ask.add_argument("--system", help="system prompt")
    ask.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(PRICES))
    ask.add_argument("--effort", choices=EFFORTS, help="default: the model's own")
    ask.add_argument("--max-tokens", type=positive_int, default=DEFAULT_MAX_TOKENS)
    # --stream with --json used to stream nothing and print JSON; refuse the combination.
    output = ask.add_mutually_exclusive_group()
    output.add_argument("--stream", action="store_true", help="print text as it arrives")
    output.add_argument("--json", action="store_true", help="print a JSON object instead of text")
    ask.add_argument("--dry-run", action="store_true", help="print the request; don't send it")

    listing = sub.add_parser("listing", help="extract a used-car ad into JSON (Day 06)")
    listing.add_argument("file", nargs="?", default="-", help="ad text file, or '-' for stdin")

    notes = sub.add_parser("notes", help="answer from this repo's notes with citations (Day 17)")
    notes.add_argument("question", nargs="+")
    notes.add_argument("-k", type=positive_int, default=5, help="chunks to retrieve")
    notes.add_argument("--no-expand", action="store_true", help="skip Claude's query rewrites")
    notes.add_argument("--json", action="store_true")
    return parser


def read_input(words: Sequence[str], stdin: TextIO) -> str:
    """The prompt from arguments, or from stdin when there are none (or just '-')."""
    if words and list(words) != ["-"]:
        text = " ".join(words)
    elif stdin.isatty():
        raise UsageError("no prompt given: pass it as an argument or pipe it in")
    else:
        text = stdin.read()
    if not text.strip():
        raise UsageError("the prompt is empty")
    return text.strip()


def build_request(args: argparse.Namespace, prompt: str) -> dict[str, Any]:
    """The exact keyword arguments for messages.create / messages.stream."""
    request: dict[str, Any] = {
        "model": args.model,
        "max_tokens": args.max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if args.system:
        request["system"] = args.system
    if args.effort:
        request["output_config"] = {"effort": args.effort}
    return request


def as_json(message: Any, model: str) -> dict[str, Any]:
    usage = message.usage
    return {
        "text": response_text(message),
        "model": model,
        "stop_reason": message.stop_reason,
        "usage": {
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cache_write_tokens": getattr(usage, "cache_creation_input_tokens", None) or 0,
            "cache_read_tokens": getattr(usage, "cache_read_input_tokens", None) or 0,
        },
        "cost_usd": round(usage_cost(model, usage), 6),
    }


# The SDK refuses a non-streaming request it expects to take over 10 minutes: past
# 128,000 * 600 / 3600 max_tokens. --json and plain output still need a whole message,
# so above this the CLI streams quietly and keeps only the final message.
NONSTREAMING_MAX_TOKENS = 21_333


def finished(stop_reason: str | None) -> bool:
    return stop_reason in ("end_turn", "stop_sequence")


def cmd_ask(
    args: argparse.Namespace,
    client_factory: Callable[[], anthropic.Anthropic],
    stdin: TextIO,
    out: TextIO,
    err: TextIO,
) -> int:
    request = build_request(args, read_input(args.prompt, stdin))
    if args.dry_run:
        print(json.dumps(request, indent=2), file=out)
        return EXIT_OK
    client = client_factory()
    if args.stream:
        with client.messages.stream(**request) as stream:
            for text in stream.text_stream:
                out.write(text)
                out.flush()
            message = stream.get_final_message()
        out.write("\n")
    else:
        if request["max_tokens"] > NONSTREAMING_MAX_TOKENS:  # create() would raise
            with client.messages.stream(**request) as stream:
                message = stream.get_final_message()
        else:
            message = client.messages.create(**request)
        if args.json:
            print(json.dumps(as_json(message, args.model), indent=2), file=out)
        else:
            print(response_text(message), file=out)
    if warning := common.stop_warning(message.stop_reason):
        print(f"warning: {warning}", file=err)
    return EXIT_OK if finished(message.stop_reason) else EXIT_INCOMPLETE


def cmd_listing(
    args: argparse.Namespace,
    client_factory: Callable[[], anthropic.Anthropic],
    stdin: TextIO,
    out: TextIO,
    err: TextIO,
) -> int:
    from day06_structured_output import check_listing, extract_listing

    if args.file == "-":
        text = read_input([], stdin)
    else:
        path = Path(args.file)
        if not path.is_file():
            raise UsageError(f"no such file: {args.file}")
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:  # unreadable, or not a text file
            raise UsageError(f"can't read {args.file} as UTF-8 text: {exc}") from exc
        if not text.strip():  # same rule as stdin: don't pay to extract nothing
            raise UsageError(f"{args.file} is empty")
    listing = extract_listing(client_factory(), text)
    print(listing.model_dump_json(indent=2), file=out)
    for problem in check_listing(listing):
        print(f"warning: {problem}", file=err)
    return EXIT_OK


def cmd_notes(
    args: argparse.Namespace,
    client_factory: Callable[[], anthropic.Anthropic],
    stdin: TextIO,
    out: TextIO,
    err: TextIO,
) -> int:
    from day17_rag_pipeline import RagPipeline

    question = " ".join(args.question).strip()
    if not question:  # `ai notes ""`: refuse before indexing the notes or paying for expansion
        raise UsageError("the question is empty")
    pipeline = RagPipeline.from_notes(client_factory(), expand=not args.no_expand, k=args.k)
    result = pipeline.ask(question)
    if args.json:
        payload = {
            "answer": result.text,
            "answerable": result.answer.answerable if result.answer else False,
            "sources": result.verified,
            "unverified_sources": result.unverified,
            "queries": result.queries,
        }
        print(json.dumps(payload, indent=2), file=out)
    else:
        print(result.text, file=out)
        for source in result.verified:
            print(f"  - {source}", file=out)
    if result.unverified:
        print(f"warning: cites chunks it wasn't shown: {result.unverified}", file=err)
    answered = result.answer is not None and result.answer.answerable
    return EXIT_OK if answered else EXIT_INCOMPLETE


COMMANDS = {"ask": cmd_ask, "listing": cmd_listing, "notes": cmd_notes}


def main(
    argv: Sequence[str] | None = None,
    client_factory: Callable[[], anthropic.Anthropic] | None = None,
    stdin: TextIO | None = None,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    """Run the CLI and return its exit code. Everything is injectable for tests."""
    stdin, out, err = stdin or sys.stdin, out or sys.stdout, err or sys.stderr
    parser = build_parser()
    args = parser.parse_args(argv)  # exits 2 itself on bad usage
    factory = client_factory or (lambda: common.make_client())
    try:
        with friendly_api_errors():
            return COMMANDS[args.command](args, factory, stdin, out, err)
    except UsageError as exc:
        parser.print_usage(err)
        print(f"{parser.prog}: error: {exc}", file=err)
        return EXIT_USAGE
    except common.IncompleteOutputError as exc:  # listing/notes: refused or cut off
        print(f"error: {exc}", file=err)
        return EXIT_INCOMPLETE
    except SystemExit as exc:  # friendly_api_errors and make_client exit with a message
        if isinstance(exc.code, str):
            print(exc.code, file=err)
            return EXIT_ERROR
        raise


if __name__ == "__main__":
    if not sys.argv[1:]:  # bare `python day21_cli.py`: show what it does, as a demo
        sys.argv += ["ask", "--dry-run", "Explain prompt caching in two sentences."]
    if exit_code := main():
        raise SystemExit(exit_code)
