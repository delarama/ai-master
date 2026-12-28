import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from sdk_fake import fake_client

import day20_prompt_iteration_log as d20
from day19_regression_evals import PROMPTS, CaseResult, load_cases
from day20_prompt_iteration_log import (
    Entry,
    append_entry,
    change,
    load_log,
    make_entry,
    parse_args,
    prompt_sha,
    render,
    run_and_log,
    wilson_interval,
)

WHEN = datetime(2026, 12, 13, 17, 0, tzinfo=UTC)


def results(**passes):
    """CaseResults with 3 samples each and 100/20 tokens per sample, priced on Sonnet 5.5."""
    return {
        name: CaseResult(p, 3, (), "", input_tokens=300, output_tokens=60, cost_usd=0.0012)
        for name, p in passes.items()
    }


def entry(run=1, hypothesis="h", **passes):
    return make_entry(run, "v2", PROMPTS["v2"], hypothesis, results(**passes), when=WHEN)


# --- statistics ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("passes", "total", "low", "high"),
    [(9, 12, 0.468, 0.911), (0, 12, 0.0, 0.243), (12, 12, 0.757, 1.0), (6, 12, 0.254, 0.746)],
)
def test_wilson_interval_matches_known_values(passes, total, low, high):
    lo, hi = wilson_interval(passes, total)
    assert (lo, hi) == (pytest.approx(low, abs=1e-3), pytest.approx(high, abs=1e-3))


def test_wilson_interval_stays_within_0_and_1_and_narrows_with_more_samples():
    assert wilson_interval(1, 1)[1] <= 1.0 and wilson_interval(0, 1)[0] >= 0.0
    narrow, wide = wilson_interval(90, 120), wilson_interval(9, 12)
    assert narrow[1] - narrow[0] < wide[1] - wide[0]


@pytest.mark.parametrize(("passes", "total"), [(0, 0), (5, 4), (-1, 4)])
def test_wilson_interval_rejects_impossible_counts(passes, total):
    with pytest.raises(ValueError):
        wilson_interval(passes, total)


def test_prompt_sha_changes_with_any_edit():
    assert prompt_sha("Summarise.") == prompt_sha("Summarise.")
    assert prompt_sha("Summarise.") != prompt_sha("Summarise. ")
    assert len(prompt_sha("x")) == 10


# --- entries -------------------------------------------------------------------


def test_make_entry_totals_rates_tokens_and_cost():
    e = entry(a=3, b=1)
    assert (e.passes, e.total, e.samples) == (4, 6, 3)
    assert e.rates == {"a": 1.0, "b": pytest.approx(1 / 3)}
    assert (e.input_tokens, e.output_tokens) == (600, 120)
    # The run's cost is the sum of each case's per-call cost, never re-priced from totals.
    assert e.cost_usd == pytest.approx(2 * 0.0012)
    assert e.sha == prompt_sha(PROMPTS["v2"])
    assert e.when == "2026-12-13T17:00:00+00:00"


def test_make_entry_requires_a_hypothesis_and_results():
    with pytest.raises(ValueError, match="hypothesis"):
        entry(hypothesis="  ", a=3)
    with pytest.raises(ValueError):
        make_entry(1, "v2", "p", "h", {})


def test_log_is_append_only_and_round_trips(tmp_path):
    path = tmp_path / "evals" / "log.jsonl"
    assert load_log(path) == []
    first, second = entry(1, a=1), entry(2, a=3)
    append_entry(first, path)
    before = path.read_text()
    append_entry(second, path)
    assert path.read_text().startswith(before)  # earlier lines untouched
    assert load_log(path) == [first, second]
    assert json.loads(path.read_text().splitlines()[0])["run"] == 1


# --- comparing runs -------------------------------------------------------------


def test_change_reports_delta_noise_and_regressions():
    before = entry(1, a=3, b=0, c=3, d=0)  # 6/12
    after = entry(2, a=0, b=3, c=3, d=3)  # 9/12, but "a" broke
    c = change(before, after)
    assert c.delta == pytest.approx(25.0)
    assert not c.distinguishable  # 50% vs 75% on 12 samples: intervals overlap
    assert c.regressions == ["a"]


def test_change_is_distinguishable_with_a_big_enough_gap():
    many = {f"c{i}": 0 for i in range(10)}
    all_pass = {f"c{i}": 3 for i in range(10)}
    assert change(entry(1, **many), entry(2, **all_pass)).distinguishable  # 0/30 vs 30/30


def test_render_shows_each_run_against_the_one_before():
    assert render([]) == "_No runs logged yet._"
    table = render(
        [entry(1, hypothesis="baseline", a=3, b=0), entry(2, hypothesis="a|b", a=0, b=3)]
    )
    rows = table.splitlines()
    assert len(rows) == 4  # header, divider, two runs
    assert "3/6 = 50% (" in rows[2] and "| – | – |" in rows[2]
    assert "+0 pts (within noise)" in rows[3] and "| a |" in rows[3]
    assert "a\\|b" in rows[3]  # a pipe in the hypothesis can't break the table
    assert f"`{prompt_sha(PROMPTS['v2'])}`" in rows[2]


# --- running ---------------------------------------------------------------------


def reply(text):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
    )


def client_for_suite():
    client = fake_client()
    client.messages.create.return_value = reply("2018 Civic $17,500 45,000 F-150 9,900 no price")
    return client


def test_run_and_log_dry_run_does_not_write(tmp_path):
    path = tmp_path / "log.jsonl"
    e = run_and_log(client_for_suite(), parse_args(["--samples", "1"]), path)
    assert e.run == 1 and e.hypothesis == "(dry run)"
    assert e.total == len(load_cases())
    assert e.input_tokens == 100 * len(load_cases())
    assert not path.exists()


def test_run_and_log_record_appends_and_numbers_runs(tmp_path):
    path = tmp_path / "log.jsonl"
    args = parse_args(
        ["--samples", "1", "--record", "--hypothesis", "v1 is vaguer", "--prompt", "v1"]
    )
    run_and_log(client_for_suite(), args, path)
    second = run_and_log(client_for_suite(), args, path)
    assert second.run == 2
    assert [e.version for e in load_log(path)] == ["v1", "v1"]


def test_main_refuses_to_record_without_a_hypothesis(tmp_path):
    with pytest.raises(SystemExit, match="needs --hypothesis"):
        d20.main(["--record"], log_path=tmp_path / "log.jsonl")


def test_main_dry_run_shows_the_run_in_the_table_without_logging(monkeypatch, tmp_path, capsys):
    path = tmp_path / "log.jsonl"
    append_entry(entry(1, a=3), path)
    monkeypatch.setattr(d20, "make_client", client_for_suite)
    d20.main(["--samples", "1"], log_path=path)
    out = capsys.readouterr().out
    assert "dry run" in out and "| 2 |" in out
    assert len(load_log(path)) == 1


def test_main_show_prints_the_log_only(tmp_path, capsys):
    path = tmp_path / "log.jsonl"
    append_entry(entry(1, hypothesis="first", a=3), path)
    d20.main(["--show"], log_path=path)
    assert "first" in capsys.readouterr().out


def test_entry_fields_survive_json():
    e = entry(1, a=2)
    assert Entry(**json.loads(json.dumps(e.__dict__))) == e


@pytest.mark.parametrize(
    "bad_line", ['{"run": 1', '{"run": 1, "when": "x"}', '{"unknown": 1}', "[1, 2]"]
)
def test_load_log_names_the_bad_line(tmp_path, bad_line):
    path = tmp_path / "log.jsonl"
    append_entry(entry(1, a=3), path)
    with path.open("a") as log:
        log.write(bad_line + "\n")
    with pytest.raises(ValueError, match="log.jsonl:2: not a valid log entry"):
        load_log(path)


def test_dropping_a_failing_case_is_not_an_improvement():
    before = entry(1, a=3, b=0)  # 3/6
    after = entry(2, a=3)  # 3/3: "better" only because b was dropped
    c = change(before, after)
    assert c.delta == pytest.approx(50.0)
    assert c.missing == ["b"] and not c.same_cases
    row = render([before, after]).splitlines()[3]
    assert "not comparable" in row and "b (missing)" in row


def test_a_new_case_marks_the_runs_as_not_comparable():
    c = change(entry(1, a=3), entry(2, a=3, b=3))
    assert c.new == ["b"] and c.missing == [] and not c.same_cases
    assert change(entry(1, a=3), entry(2, a=1)).same_cases


def test_a_model_change_marks_the_runs_as_not_comparable():
    from dataclasses import replace

    before = entry(1, a=1)
    after = replace(entry(2, a=3), model="claude-opus-5-5")
    assert not change(before, after).same_model and change(before, entry(2, a=3)).same_model
    row = render([before, after]).splitlines()[3]
    assert f"model changed from {before.model}: not comparable" in row


def test_a_torn_line_does_not_swallow_the_next_entry(tmp_path):
    path = tmp_path / "log.jsonl"
    append_entry(entry(run=1, a=3), path)
    path.write_text(path.read_text(encoding="utf-8") + '{"run": 2, "wh', encoding="utf-8")
    append_entry(entry(run=3, a=2), path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and json.loads(lines[2])["run"] == 3  # the new entry is intact
    with pytest.raises(ValueError, match="log.jsonl:2"):  # strict: the record names the line
        load_log(path)
