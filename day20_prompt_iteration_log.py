"""Day 20 — A prompt iteration log with measured results.

Prompt work goes in circles without a record: you tweak, it "feels better",
you tweak back. This script turns each attempt into a log entry:

- **Hypothesis first**: what you changed and what you expect, written *before*
  the run, so the result can prove you wrong.
- **Exact prompt identity**: a short SHA-256 of the prompt text. "v2" can be
  edited; a hash can't, so every number in the log ties to exact wording.
- **Measured, with uncertainty**: Day 19's suite gives passes out of samples.
  A 95% Wilson interval shows how much that number could move by chance alone;
  12 samples can't tell 75% from 90%.
- **Compared with the previous entry**: pass-rate change, per-case regressions
  (Day 19's rule: a broken case counts even if the average rose), and cost.
- **Append-only JSONL** (`evals/iteration_log.jsonl`), rendered as a Markdown
  table for the notes.

Usage:
    python day20_prompt_iteration_log.py --prompt v2 --hypothesis "..."           # dry run
    python day20_prompt_iteration_log.py --prompt v2 --hypothesis "..." --record  # append
    python day20_prompt_iteration_log.py --show                                   # table only
"""

import argparse
import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import anthropic

from common import DEFAULT_MODEL, friendly_api_errors, make_client, positive_int
from day19_regression_evals import PROMPTS, CaseResult, compare, load_cases, run_suite
from pricing import format_usd

LOG = Path(__file__).resolve().parent / "evals" / "iteration_log.jsonl"


def prompt_sha(prompt: str) -> str:
    """A short fingerprint of the exact prompt text."""
    return hashlib.sha256(prompt.encode()).hexdigest()[:10]


def wilson_interval(passes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a pass rate (Wilson score interval).

    Better than "rate ± 2 standard errors" for small samples and rates near 0 or
    1, where that simple formula gives impossible bounds like 105%.
    """
    if total < 1 or not 0 <= passes <= total:
        raise ValueError("need 0 <= passes <= total and total >= 1")
    p = passes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return max(0.0, centre - margin), min(1.0, centre + margin)


@dataclass(frozen=True)
class Entry:
    run: int
    when: str  # ISO 8601, UTC
    version: str
    sha: str
    model: str
    hypothesis: str
    samples: int
    passes: int
    total: int
    rates: dict[str, float]
    input_tokens: int
    output_tokens: int
    cost_usd: float
    notes: str = ""

    @property
    def pass_rate(self) -> float:
        return self.passes / self.total

    @property
    def interval(self) -> tuple[float, float]:
        return wilson_interval(self.passes, self.total)


def make_entry(
    run: int,
    version: str,
    prompt: str,
    hypothesis: str,
    results: dict[str, CaseResult],
    model: str = DEFAULT_MODEL,
    when: datetime | None = None,
) -> Entry:
    if not hypothesis.strip():
        raise ValueError("write the hypothesis before the run; that's the point of the log")
    if not results:
        raise ValueError("no results to log")
    tokens_in = sum(r.input_tokens for r in results.values())
    tokens_out = sum(r.output_tokens for r in results.values())
    return Entry(
        run=run,
        when=(when or datetime.now(UTC)).isoformat(timespec="seconds"),
        version=version,
        sha=prompt_sha(prompt),
        model=model,
        hypothesis=hypothesis.strip(),
        samples=next(iter(results.values())).samples,
        passes=sum(r.passes for r in results.values()),
        total=sum(r.samples for r in results.values()),
        rates={name: r.rate for name, r in sorted(results.items())},
        input_tokens=tokens_in,
        output_tokens=tokens_out,
        cost_usd=sum(r.cost_usd for r in results.values()),  # priced per call in run_case
    )


def load_log(path: Path = LOG) -> list[Entry]:
    if not path.exists():
        return []
    entries = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entries.append(Entry(**json.loads(line)))
        except (json.JSONDecodeError, TypeError) as exc:
            # A hand-edited or truncated line: say where, instead of a bare KeyError/TypeError.
            raise ValueError(f"{path.name}:{lineno}: not a valid log entry ({exc})") from exc
    return entries


def append_entry(entry: Entry, path: Path = LOG) -> None:
    """Append-only: past entries are the record, never rewritten."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(asdict(entry), sort_keys=True) + "\n")


@dataclass(frozen=True)
class Change:
    delta: float  # pass-rate change in percentage points
    distinguishable: bool  # the two 95% intervals don't overlap
    regressions: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)  # cases the new run didn't include
    new: list[str] = field(default_factory=list)  # cases only the new run included
    same_model: bool = True  # a model change moves results without the prompt changing

    @property
    def same_cases(self) -> bool:
        return not self.missing and not self.new


def change(previous: Entry, current: Entry) -> Change:
    """How `current` differs from `previous`, and whether it's more than noise.

    Non-overlapping intervals is a conservative test: it misses some real
    differences, but when it says "distinguishable" you can believe it.
    """
    (lo_a, hi_a), (lo_b, hi_b) = previous.interval, current.interval
    diff = compare(previous.rates, current.rates)
    return Change(
        delta=100 * (current.pass_rate - previous.pass_rate),
        distinguishable=hi_a < lo_b or hi_b < lo_a,
        regressions=diff.regressions,
        missing=diff.missing,
        new=diff.new,
        same_model=previous.model == current.model,
    )


def render(entries: Sequence[Entry]) -> str:
    """The log as a Markdown table, oldest first."""
    if not entries:
        return "_No runs logged yet._"
    lines = [
        "| # | date | prompt | sha | pass rate (95% CI) | Δ vs previous "
        "| regressions | cost | hypothesis |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for i, entry in enumerate(entries):
        lo, hi = entry.interval
        rate = f"{entry.passes}/{entry.total} = {entry.pass_rate:.0%} ({lo:.0%}–{hi:.0%})"
        if i == 0:
            delta, regressions = "–", "–"
        else:
            c = change(entries[i - 1], entry)
            delta = f"{c.delta:+.0f} pts" + ("" if c.distinguishable else " (within noise)")
            if not c.same_cases:
                # Dropping a failing case raises the rate without any prompt getting better.
                delta += " (different cases: not comparable)"
            if not c.same_model:
                delta += f" (model changed from {entries[i - 1].model}: not comparable)"
            problems = c.regressions + [f"{name} (missing)" for name in c.missing]
            regressions = ", ".join(problems) or "none"
        hypothesis = entry.hypothesis.replace("|", "\\|")
        lines.append(
            f"| {entry.run} | {entry.when[:10]} | {entry.version} | `{entry.sha}` | {rate} "
            f"| {delta} | {regressions} | {format_usd(entry.cost_usd)} | {hypothesis} |"
        )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a prompt version and log the result.")
    parser.add_argument("--prompt", choices=sorted(PROMPTS), default="v2")
    parser.add_argument("--hypothesis", default="", help="required with --record")
    parser.add_argument("--samples", type=positive_int, default=3)
    parser.add_argument("--record", action="store_true", help="append the run to the log")
    parser.add_argument("--show", action="store_true", help="print the log and exit")
    return parser.parse_args(argv)


def run_and_log(
    client: anthropic.Anthropic, args: argparse.Namespace, log_path: Path = LOG
) -> Entry:
    entries = load_log(log_path)
    results = run_suite(client, PROMPTS[args.prompt], load_cases(), args.samples)
    # A dry run may skip the hypothesis; a recorded run may not (make_entry refuses).
    hypothesis = args.hypothesis or ("" if args.record else "(dry run)")
    entry = make_entry(len(entries) + 1, args.prompt, PROMPTS[args.prompt], hypothesis, results)
    if args.record:
        append_entry(entry, log_path)
    return entry


def main(argv: Sequence[str] | None = None, log_path: Path = LOG) -> None:
    args = parse_args(argv)
    entries = load_log(log_path)
    if not args.show:
        if args.record and not args.hypothesis.strip():
            raise SystemExit("--record needs --hypothesis: say what you expect before you look")
        with friendly_api_errors():
            entry = run_and_log(make_client(), args, log_path)
        print(f"run {entry.run}: {args.prompt} ({entry.sha}) {entry.passes}/{entry.total} passed")
        if not args.record:
            print("(dry run, shown last below: add --record to append it to the log)")
        entries = [*entries, entry]
    print()
    print(render(entries))


if __name__ == "__main__":
    main()
