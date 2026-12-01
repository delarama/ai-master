"""Every day ships complete: script, tests, notes, a README row and a ticked roadmap entry.

Days are added by an automated daily build, so this catches a half-finished day
(e.g. notes forgotten) before it merges.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DAYS = sorted(
    (int(m.group(1)), p.name)
    for p in ROOT.glob("day[0-9][0-9]_*.py")
    if (m := re.match(r"day(\d\d)_", p.name))
)
README = (ROOT / "README.md").read_text()
ROADMAP = (ROOT / "ROADMAP.md").read_text()


def test_days_are_numbered_without_gaps():
    numbers = [n for n, _ in DAYS]
    assert numbers == list(range(1, len(numbers) + 1))


@pytest.mark.parametrize(("day", "script"), DAYS)
def test_day_is_complete(day, script):
    nn = f"{day:02d}"
    assert (ROOT / "notes" / f"day{nn}.md").exists(), "missing notes"
    assert list((ROOT / "tests").glob(f"test_day{nn}_*.py")), "missing tests"
    assert f"[`{script}`]({script})" in README, "missing README progress row"
    assert re.search(rf"- \[x\] Day {nn} —", ROADMAP), "roadmap entry not ticked"


def test_roadmap_has_no_ticked_day_without_a_script():
    ticked = {int(n) for n in re.findall(r"- \[x\] Day (\d\d) —", ROADMAP)}
    assert ticked == {n for n, _ in DAYS}
