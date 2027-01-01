"""Day 05 — Token counting & cost estimation.

Counts the input tokens of a request *before* sending it (free, via
`messages.count_tokens`), estimates what it would cost on each current model,
then sends it once and prices the real usage reported in the response.

Prices live in `pricing.py`, a dated snapshot shared by every script, so check
https://claude.com/pricing before relying on them for budgeting.
"""

import anthropic

from common import (
    BUYER_OPENING,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    SELLER_SYSTEM_PROMPT,
    friendly_api_errors,
    make_client,
)
from pricing import PRICES, PRICES_AS_OF, format_usd, tokens_cost, usage_cost


def cost_usd(model: str, input_tokens: int, output_tokens: int = 0) -> float:
    """Dollar cost of a request with the given token counts on `model`."""
    return tokens_cost(model, input_tokens, output_tokens)


def count_input_tokens(client: anthropic.Anthropic, model: str, system: str, user: str) -> int:
    """Input tokens the request would use, without running the model."""
    result = client.messages.count_tokens(
        model=model,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return result.input_tokens


def estimate_table(input_tokens: int, assumed_output_tokens: int) -> str:
    """One line per model: estimated cost for the same token counts."""
    lines = [f"{'model':<20} {'est. cost':>12}   (as of {PRICES_AS_OF})"]
    for model in PRICES:
        lines.append(
            f"{model:<20} {format_usd(cost_usd(model, input_tokens, assumed_output_tokens)):>12}"
        )
    return "\n".join(lines)


def describe_actual_cost(model: str, usage: anthropic.types.Usage) -> str:
    """One line pricing the real token usage reported by a response.

    Priced with usage_cost, so cache writes and reads count too: input_tokens alone
    leaves them out, and a cached call would be reported as cheaper than it was.
    """
    written = getattr(usage, "cache_creation_input_tokens", None) or 0
    read = getattr(usage, "cache_read_input_tokens", None) or 0
    cache = f" (+{written} cache write, {read} cache read)" if written or read else ""
    return (
        f"Actual on {model}: {usage.input_tokens} in{cache} / "
        f"{usage.output_tokens} out = {format_usd(usage_cost(model, usage))}"
    )


if __name__ == "__main__":
    with friendly_api_errors():
        client = make_client()
        n_in = count_input_tokens(client, DEFAULT_MODEL, SELLER_SYSTEM_PROMPT, BUYER_OPENING)
        print(f"Input tokens (counted before sending): {n_in}")
        print("\nEstimate assuming a 200-token reply:")
        print(estimate_table(n_in, assumed_output_tokens=200))

        response = client.messages.create(
            model=DEFAULT_MODEL,
            max_tokens=DEFAULT_MAX_TOKENS,
            system=SELLER_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": BUYER_OPENING}],
        )
        print("\n" + describe_actual_cost(DEFAULT_MODEL, response.usage))
