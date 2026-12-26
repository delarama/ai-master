"""Model prices: the one place they live.

Prices change, so they're kept in a single dated table that every script imports.
Check https://claude.com/pricing before relying on them for budgeting.
"""

from dataclasses import dataclass
from typing import Any

PRICES_AS_OF = "2026-11-03"

# Cache writes cost a multiple of the base input price, depending on the entry's TTL.
CACHE_WRITE_MULTIPLIER = {"5m": 1.25, "1h": 2.0}


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens, standard first-party API rates."""

    input: float
    output: float
    cache_read: float
    # Some models bill long prompts at a higher rate. When the whole prompt (uncached +
    # cache writes + cache reads) exceeds `long_above` tokens, every token of the
    # request is priced at `long` instead.
    long: "Price | None" = None
    long_above: int = 0


PRICES: dict[str, Price] = {
    "claude-fable-5-2": Price(input=8.00, output=40.00, cache_read=0.20),
    "claude-opus-5-5": Price(input=4.00, output=20.00, cache_read=0.20),
    "claude-sonnet-5-5": Price(input=2.00, output=10.00, cache_read=0.10),
    # $0.10 / $0.50 for prompts up to 100K tokens, $0.50 / $2.50 beyond;
    # cache reads at the general ~0.1x rate of each tier.
    "claude-haiku-5-5": Price(
        input=0.10,
        output=0.50,
        cache_read=0.01,
        long=Price(input=0.50, output=2.50, cache_read=0.05),
        long_above=100_000,
    ),
}


def price_for(model: str) -> Price:
    try:
        return PRICES[model]
    except KeyError:
        raise ValueError(f"No price on file for {model!r}; add it to pricing.PRICES.") from None


def format_usd(amount: float) -> str:
    """Show tiny amounts readably: $0.000123 rather than $0.00."""
    return f"${amount:.6f}" if amount < 0.01 else f"${amount:.4f}"


def tokens_cost(
    model: str,
    input_tokens: int,
    output_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_read_tokens: int = 0,
    ttl: str = "5m",
) -> float:
    """Dollar cost of a request's token counts on `model`, caching included.

    `input_tokens` from the API excludes cached tokens, which are reported
    separately; leaving them out under-reports the cost of any cached request.
    """
    if ttl not in CACHE_WRITE_MULTIPLIER:
        raise ValueError(f"Unknown cache TTL {ttl!r}; use one of {sorted(CACHE_WRITE_MULTIPLIER)}")
    price = price_for(model)
    prompt_tokens = input_tokens + cache_write_tokens + cache_read_tokens
    if price.long is not None and prompt_tokens > price.long_above:
        price = price.long
    return (
        input_tokens * price.input
        + cache_write_tokens * price.input * CACHE_WRITE_MULTIPLIER[ttl]
        + cache_read_tokens * price.cache_read
        + output_tokens * price.output
    ) / 1_000_000


def usage_cost(model: str, usage: Any, ttl: str = "5m") -> float:
    """`tokens_cost` for an API `usage` object (cache fields may be absent or None)."""
    return tokens_cost(
        model,
        usage.input_tokens,
        usage.output_tokens,
        getattr(usage, "cache_creation_input_tokens", None) or 0,
        getattr(usage, "cache_read_input_tokens", None) or 0,
        ttl,
    )
