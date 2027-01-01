"""Day 14 — Prompt caching for long context.

A dealership assistant answers several questions about the same long policy
handbook. Without caching, every question re-sends (and re-bills) the whole
handbook. With a `cache_control` breakpoint on the handbook, the first request
writes it to the cache and later requests read it back for a fraction of the price.

How caching works, in short:
- It's a **prefix** match: everything up to the breakpoint must be byte-identical
  across requests. Put stable content first (the handbook), varying content last
  (the question).
- `response.usage` is the only ground truth: `cache_creation_input_tokens` (written,
  1.25x price), `cache_read_input_tokens` (read; 0.05x on Sonnet/Opus 5.5) and
  `input_tokens` (the uncached remainder).
- Prefixes under the model's minimum (512 tokens on current models) silently don't
  cache, and the default entry lives 5 minutes (refreshed on every hit).
- A timestamp or random ID in the system prompt silently breaks it, which is the
  most common caching bug. `check_caching()` flags runs where nothing was read back.
"""

from dataclasses import dataclass
from typing import Any

import anthropic

from common import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    final_answer,
    friendly_api_errors,
    make_client,
)
from pricing import cache_write_1h, format_usd, tokens_cost

QUESTIONS = [
    "What's the return window, and who pays for the inspection if a car comes back?",
    "Can a salesperson approve a $900 discount on their own?",
    "What do we need from a buyer before a test drive?",
]

_TOPICS = [
    (
        "Returns",
        "Buyers may return a vehicle within 7 days or 400 km, whichever comes first. "
        "The dealership pays for the return inspection unless the car was damaged after sale.",
    ),
    (
        "Discounts",
        "Salespeople may approve discounts up to $500. Discounts from $501 to $2,000 "
        "need a sales manager; anything larger needs the general manager in writing.",
    ),
    (
        "Test drives",
        "Before a test drive, photocopy a valid driver's licence, confirm insurance, "
        "and record the odometer. Drives are limited to 30 minutes with staff present.",
    ),
    (
        "Trade-ins",
        "Trade-in offers are valid for 5 days and require a lien search and a "
        "completed condition report signed by the appraiser.",
    ),
    (
        "Financing",
        "Quote the APR and the total cost of borrowing on every finance offer. "
        "Never state a monthly payment without the term and APR next to it.",
    ),
    (
        "Warranty",
        "Certified vehicles carry 12 months or 20,000 km of powertrain coverage. "
        "Warranty claims must be filed within 14 days of the fault being found.",
    ),
]


def build_handbook() -> str:
    """A long, deterministic policy handbook (byte-identical on every call)."""
    sections = []
    for number, (title, rule) in enumerate(_TOPICS, start=1):
        detail = " ".join(
            f"Clause {number}.{k}: staff must apply the {title.lower()} policy consistently, "
            f"record the decision in the deal file, and escalate exceptions to a manager."
            for k in range(1, 9)
        )
        sections.append(f"## {number}. {title}\n{rule}\n{detail}")
    return "# Dealership Policy Handbook (rev. 2026-11)\n\n" + "\n\n".join(sections)


def cached_system(handbook: str) -> list[anthropic.types.TextBlockParam]:
    """The handbook as a system block with a cache breakpoint at its end."""
    return [
        {"type": "text", "text": "Answer using only the handbook below. Quote the clause."},
        {"type": "text", "text": handbook, "cache_control": {"type": "ephemeral"}},
    ]


def ask(client: anthropic.Anthropic, handbook: str, question: str) -> anthropic.types.Message:
    return client.messages.create(
        model=DEFAULT_MODEL,
        max_tokens=DEFAULT_MAX_TOKENS,
        system=cached_system(handbook),
        messages=[{"role": "user", "content": question}],  # varying part goes last
    )


@dataclass(frozen=True)
class CacheCost:
    with_cache: float
    without_cache: float

    @property
    def saved_percent(self) -> float:
        return 0.0 if not self.without_cache else 100 * (1 - self.with_cache / self.without_cache)


def input_cost(usages: list[Any], model: str = DEFAULT_MODEL) -> CacheCost:
    """Input cost of a run with caching, versus the same tokens all billed at full price."""
    # Priced per request through pricing.tokens_cost (not a copy of its formula), so
    # tiers that depend on prompt size, like Haiku 5.5's over 100K tokens, apply here too.
    with_cache = without = 0.0
    for u in usages:
        written = u.cache_creation_input_tokens or 0
        read = u.cache_read_input_tokens or 0
        with_cache += tokens_cost(
            model, u.input_tokens, 0, written, read, cache_write_1h_tokens=cache_write_1h(u)
        )
        without += tokens_cost(model, u.input_tokens + written + read)
    return CacheCost(with_cache, without)


def check_caching(usages: list[Any]) -> str | None:
    """A warning if the cache never paid off; None if later requests read from it."""
    if len(usages) < 2:
        return None
    # Reads mean the cache paid off. Check them first: a cache still warm from an
    # earlier run (within 5 minutes) is read by every request and written by none.
    if any(u.cache_read_input_tokens for u in usages):
        return None
    if not any(u.cache_creation_input_tokens for u in usages):
        return (
            "Nothing was cached: is the prefix under the model's minimum "
            "(512 tokens on current models, up to 4096 on some older ones)?"
        )
    # Written, but no request ever read it back.
    return (
        "The cache was written but never read: something in the prefix changes "
        "between requests (a timestamp, a random ID, reordered tools?)."
    )


if __name__ == "__main__":
    with friendly_api_errors():
        client = make_client()
        handbook = build_handbook()
        usages = []
        for question in QUESTIONS:
            reply = ask(client, handbook, question)
            u = reply.usage
            usages.append(u)
            print(f"Q: {question}\nA: {final_answer(reply)}")
            print(
                f"   [written {u.cache_creation_input_tokens or 0}, read "
                f"{u.cache_read_input_tokens or 0}, uncached {u.input_tokens} tokens]\n"
            )
        cost = input_cost(usages)
        print(
            f"Input cost: {format_usd(cost.with_cache)} with caching vs "
            f"{format_usd(cost.without_cache)} without ({cost.saved_percent:.0f}% saved)"
        )
        if warning := check_caching(usages):
            print(f"WARNING: {warning}")
