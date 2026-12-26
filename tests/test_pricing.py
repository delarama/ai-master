import pytest

import pricing


def test_unknown_model_names_the_table_to_update():
    with pytest.raises(ValueError, match="pricing.PRICES"):
        pricing.price_for("claude-made-up")


def test_prices_are_internally_consistent():
    for model, price in pricing.PRICES.items():
        assert price.output > price.input > price.cache_read > 0, model


def test_cache_write_costs_more_than_plain_input():
    assert pricing.CACHE_WRITE_MULTIPLIER["1h"] > pricing.CACHE_WRITE_MULTIPLIER["5m"] > 1


def test_prices_are_dated():
    assert pricing.PRICES_AS_OF.count("-") == 2


def test_format_usd_keeps_small_amounts_visible():
    assert pricing.format_usd(0.000123) == "$0.000123"
    assert pricing.format_usd(2.5) == "$2.5000"


def test_tokens_cost_prices_every_kind_of_token():
    # Sonnet 5.5: $2 in, $10 out, $0.10 cache read; 5-minute cache writes cost 1.25x input.
    cost = pricing.tokens_cost(
        "claude-sonnet-5-5",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cache_write_tokens=1_000_000,
        cache_read_tokens=1_000_000,
    )
    assert cost == pytest.approx(2.0 + 10.0 + 2.5 + 0.10)
    assert pricing.tokens_cost(
        "claude-sonnet-5-5", 1_000_000, cache_write_tokens=1_000_000, ttl="1h"
    ) == (pytest.approx(2.0 + 4.0))


def test_usage_cost_counts_cached_tokens_and_tolerates_missing_fields():
    from types import SimpleNamespace

    cached = SimpleNamespace(
        input_tokens=100,
        output_tokens=0,
        cache_creation_input_tokens=None,
        cache_read_input_tokens=900_000,
    )
    # 900K tokens read from cache are most of the bill's input; ignoring them hides it.
    assert pricing.usage_cost("claude-sonnet-5-5", cached) == pytest.approx(
        (100 * 2 + 900_000 * 0.10) / 1e6
    )
    plain = SimpleNamespace(input_tokens=1000, output_tokens=200)  # no cache fields at all
    assert pricing.usage_cost("claude-sonnet-5-5", plain) == pytest.approx(
        (1000 * 2 + 200 * 10) / 1e6
    )


def test_haiku_long_prompts_are_billed_at_the_higher_tier():
    # Up to 100K prompt tokens: $0.10 in / $0.50 out.
    assert pricing.tokens_cost("claude-haiku-5-5", 100_000, 1000) == pytest.approx(
        (100_000 * 0.10 + 1000 * 0.50) / 1_000_000
    )
    # One token more and the whole request moves to $0.50 / $2.50.
    assert pricing.tokens_cost("claude-haiku-5-5", 100_001, 1000) == pytest.approx(
        (100_001 * 0.50 + 1000 * 2.50) / 1_000_000
    )


def test_cached_tokens_count_towards_the_long_prompt_threshold():
    # 10 uncached + 100K read from cache is a 100,010-token prompt.
    cost = pricing.tokens_cost("claude-haiku-5-5", 10, 0, cache_read_tokens=100_000)
    assert cost == pytest.approx((10 * 0.50 + 100_000 * 0.05) / 1_000_000)


def test_models_without_a_long_tier_keep_one_rate():
    small = pricing.tokens_cost("claude-sonnet-5-5", 1, 0)
    assert pricing.tokens_cost("claude-sonnet-5-5", 500_000, 0) == pytest.approx(small * 500_000)


def test_long_tiers_are_consistent_and_cost_more():
    for model, price in pricing.PRICES.items():
        if price.long:
            assert price.long_above > 0, model
            assert price.long.output > price.long.input > price.long.cache_read > 0, model
            assert price.long.input > price.input and price.long.output > price.output, model


def test_unknown_cache_ttl_is_a_clear_error():
    with pytest.raises(ValueError, match="Unknown cache TTL"):
        pricing.tokens_cost("claude-opus-5-5", 1, ttl="10m")
