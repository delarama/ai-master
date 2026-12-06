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
