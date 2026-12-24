"""Smoke-test each script's `__main__` demo against the signature-checked fake client.

The demos are what a reader actually runs, but they need a real API key, so unit
tests never touched them. Here `common.make_client` is swapped for a fake that
returns canned responses, and every script is run end to end with `runpy`.
"""

import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sdk_fake import fake_client

import common
from day06_structured_output import CarListing
from day12_vision import DashboardReading
from day17_rag_pipeline import QueryExpansion, RagAnswer
from day18_llm_judge import RAG_RUBRIC, CriterionScore, Preference, Verdict

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = sorted(p.name for p in ROOT.glob("day[0-9][0-9]_*.py"))

USAGE = SimpleNamespace(  # same fields as a real anthropic Usage object
    input_tokens=120, output_tokens=40, cache_creation_input_tokens=0, cache_read_input_tokens=0
)
MESSAGE = SimpleNamespace(
    content=[SimpleNamespace(type="text", text="Yes, it's available. $17,500.")],
    stop_reason="end_turn",
    usage=USAGE,
)
LISTING = CarListing(
    make="Honda",
    model="Civic",
    year=2018,
    price_usd=18000,
    mileage_km=92000,
    features=["sunroof"],
    red_flags=["dent"],
)

# Canned structured outputs, keyed by the name of the Pydantic model a script asks for.
# By name, not class: runpy re-executes the script, which defines a fresh class object.
PARSED = {
    "QueryExpansion": QueryExpansion(queries=["prompt cache TTL"]),
    "RagAnswer": RagAnswer(answerable=True, answer="Five minutes.", sources=[]),
    "Verdict": Verdict(
        reasoning="Matches the reference.",
        scores=[CriterionScore(criterion=c.name, score=4) for c in RAG_RUBRIC],
    ),
    "Preference": Preference(reasoning="A is complete.", better="A"),
    "DashboardReading": DashboardReading(
        odometer_km=92000, fuel_level_percent=50, warning_lights=[], is_dashboard=True
    ),
}


def canned_client():
    client = fake_client()
    client.with_options.return_value = client
    client.messages.create.return_value = MESSAGE
    client.messages.count_tokens.return_value = SimpleNamespace(input_tokens=120)
    client.messages.parse.side_effect = lambda **kw: SimpleNamespace(
        parsed_output=PARSED.get(getattr(kw.get("output_format"), "__name__", ""), LISTING),
        stop_reason="end_turn",
    )

    stream = MagicMock()
    stream.text_stream = iter(["Yes, ", "available."])
    stream.get_final_message.return_value = MESSAGE
    client.messages.stream.return_value.__enter__.return_value = stream

    runner = MagicMock()  # Day 10's SDK tool runner: one final turn, no tool calls
    runner.__iter__.return_value = iter([MESSAGE])
    runner.until_done.return_value = MESSAGE
    client.beta.messages.tool_runner.return_value = runner
    return client


def test_every_day_script_is_covered():
    assert len(SCRIPTS) >= 7


@pytest.mark.parametrize("script", SCRIPTS)
def test_demo_runs_end_to_end(script, monkeypatch, capsys):
    client = canned_client()
    monkeypatch.setattr(common, "make_client", lambda: client)
    monkeypatch.setattr("sys.argv", [script])  # run as `python dayNN_x.py`, not with pytest's args
    typed = iter(["Would you take $15,000?", ""])  # Day 03 chats once, then exits on empty input
    monkeypatch.setattr("builtins.input", lambda _: next(typed))

    runpy.run_path(str(ROOT / script), run_name="__main__")

    assert capsys.readouterr().out.strip(), f"{script} printed nothing"


@pytest.mark.parametrize(
    ("script", "make_file", "suffix", "expected_type"),
    [
        ("day12_vision.py", "png", ".png", "image"),
        ("day13_documents.py", "pdf", ".pdf", "document"),
    ],
)
def test_demo_reads_a_file_given_on_the_command_line(
    script, make_file, suffix, expected_type, monkeypatch, capsys, tmp_path
):
    from day12_vision import make_test_png
    from day13_documents import SAMPLE_REPORT, make_test_pdf

    path = tmp_path / f"user_file{suffix}"
    path.write_bytes(make_test_png() if make_file == "png" else make_test_pdf(SAMPLE_REPORT))
    # parse() answers from PARSED by model name; a return_value here would be ignored,
    # because the canned client's side_effect takes precedence.
    client = canned_client()
    monkeypatch.setattr(common, "make_client", lambda: client)
    monkeypatch.setattr("sys.argv", [script, str(path)])

    runpy.run_path(str(ROOT / script), run_name="__main__")

    assert capsys.readouterr().out.strip()
    sent = client.messages.create.call_args.kwargs["messages"][0]["content"][0]
    assert sent["type"] == expected_type  # the user's file was attached, not the sample
