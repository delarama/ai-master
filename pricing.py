"""Model prices: the one place they live.

Prices change, so they're kept in a single dated table that every script imports.
Check https://claude.com/pricing before relying on them for budgeting.
"""

from dataclasses import dataclass

PRICES_AS_OF = "2026-11-03"

# Cache writes cost a multiple of the base input price, depending on the entry's TTL.
CACHE_WRITE_MULTIPLIER = {"5m": 1.25, "1h": 2.0}


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens, standard first-party API rates."""

    input: float
    output: float
    cache_read: float


PRICES: dict[str, Price] = {
    "claude-fable-5-2": Price(input=8.00, output=40.00, cache_read=0.20),
    "claude-opus-5-5": Price(input=4.00, output=20.00, cache_read=0.20),
    "claude-sonnet-5-5": Price(input=2.00, output=10.00, cache_read=0.10),
    # Prompts up to 100K tokens; cache reads at the general ~0.1x rate.
    "claude-haiku-5-5": Price(input=0.10, output=0.50, cache_read=0.01),
}


def price_for(model: str) -> Price:
    try:
        return PRICES[model]
    except KeyError:
        raise ValueError(f"No price on file for {model!r}; add it to pricing.PRICES.") from None


def format_usd(amount: float) -> str:
    """Show tiny amounts readably: $0.000123 rather than $0.00."""
    return f"${amount:.6f}" if amount < 0.01 else f"${amount:.4f}"
