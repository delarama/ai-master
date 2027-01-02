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
    # Fast mode (`speed="fast"`, reported back as `usage.speed`) has its own rates.
    fast: "Price | None" = None


PRICES: dict[str, Price] = {
    # Fast mode: $16 / $80 (Fable 5.2) and $8 / $40 (Opus 5.5) per MTok. Cache reads
    # are assumed to double with them, like input and output; check before budgeting.
    "claude-fable-5-2": Price(
        input=8.00, output=40.00, cache_read=0.20, fast=Price(16.00, 80.00, 0.40)
    ),
    "claude-opus-5-5": Price(
        input=4.00, output=20.00, cache_read=0.20, fast=Price(8.00, 40.00, 0.40)
    ),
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
    cache_write_1h_tokens: int = 0,
    speed: str = "standard",
) -> float:
    """Dollar cost of a request's token counts on `model`, caching included.

    `input_tokens` from the API excludes cached tokens, which are reported
    separately; leaving them out under-reports the cost of any cached request.
    `cache_write_1h_tokens` is how many of `cache_write_tokens` used the 1-hour
    TTL (2x input, not 1.25x); the rest are priced at `ttl`. `speed="fast"` uses
    the model's fast-mode rates.
    """
    if ttl not in CACHE_WRITE_MULTIPLIER:
        raise ValueError(f"Unknown cache TTL {ttl!r}; use one of {sorted(CACHE_WRITE_MULTIPLIER)}")
    if not 0 <= cache_write_1h_tokens <= cache_write_tokens:
        raise ValueError("cache_write_1h_tokens must be part of cache_write_tokens")
    price = price_for(model)
    if speed == "fast":
        if price.fast is None:
            raise ValueError(f"{model} has no fast-mode price on file")
        price = price.fast
    prompt_tokens = input_tokens + cache_write_tokens + cache_read_tokens
    if price.long is not None and prompt_tokens > price.long_above:
        price = price.long
    return (
        input_tokens * price.input
        + (cache_write_tokens - cache_write_1h_tokens) * price.input * CACHE_WRITE_MULTIPLIER[ttl]
        + cache_write_1h_tokens * price.input * CACHE_WRITE_MULTIPLIER["1h"]
        + cache_read_tokens * price.cache_read
        + output_tokens * price.output
    ) / 1_000_000


def _field(obj: Any, name: str) -> Any:
    """`obj.name` or `obj[name]`: SDK objects and raw JSON dicts both work."""
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def cache_write_1h(usage: Any) -> int:
    """How many cache-write tokens used the 1-hour TTL, from `usage.cache_creation`.

    0 when the breakdown is missing (older responses, test fakes): those writes are
    then priced at the caller's `ttl`. Capped at the reported total, so a malformed
    breakdown can't make the cost go wrong in the other direction.
    """
    total = _field(usage, "cache_creation_input_tokens") or 0
    breakdown = _field(usage, "cache_creation")
    one_hour = _field(breakdown, "ephemeral_1h_input_tokens") if breakdown is not None else None
    return min(one_hour, total) if isinstance(one_hour, int) and one_hour > 0 else 0


def usage_cost(model: str, usage: Any, ttl: str = "5m") -> float:
    """`tokens_cost` for an API `usage` object (cache fields may be absent or None).

    Cache writes are priced by their real TTL when the usage breaks them down;
    `ttl` only applies to writes it doesn't.
    """
    return tokens_cost(
        model,
        _field(usage, "input_tokens"),
        _field(usage, "output_tokens"),
        _field(usage, "cache_creation_input_tokens") or 0,
        _field(usage, "cache_read_input_tokens") or 0,
        ttl,
        cache_write_1h(usage),
        # Fast mode bills about twice the standard rate; pricing it as standard would
        # report half the real cost.
        _field(usage, "speed") or "standard",
    )
