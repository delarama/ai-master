from types import SimpleNamespace

import pytest
from sdk_fake import api_message, offline_client

from day14_prompt_caching import (
    QUESTIONS,
    ask,
    build_handbook,
    cached_system,
    check_caching,
    input_cost,
)
from pricing import PRICES


def usage(uncached, written=0, read=0):
    return SimpleNamespace(
        input_tokens=uncached, cache_creation_input_tokens=written, cache_read_input_tokens=read
    )


def test_handbook_is_long_enough_to_cache_and_byte_stable():
    handbook = build_handbook()
    assert handbook == build_handbook()  # any difference would break the cache prefix
    assert len(handbook) / 4 > 512 * 2  # comfortably over the 512-token minimum


def test_breakpoint_is_on_the_handbook_block_and_question_comes_last():
    client, sent = offline_client(
        [
            api_message("m1", [{"type": "text", "text": "7 days [1.1]"}], "end_turn"),
        ]
    )
    ask(client, build_handbook(), QUESTIONS[0])

    system = sent[0]["system"]
    assert system[-1]["cache_control"] == {"type": "ephemeral"}
    assert system[-1]["text"] == build_handbook()
    assert "cache_control" not in system[0]
    assert sent[0]["messages"] == [{"role": "user", "content": QUESTIONS[0]}]


def test_system_prefix_is_identical_for_every_question():
    handbook = build_handbook()
    assert all(cached_system(handbook) == cached_system(handbook) for _ in QUESTIONS)


def test_input_cost_prices_writes_reads_and_uncached_tokens():
    base = PRICES["claude-sonnet-5-5"].input  # $2 / MTok
    run = [usage(20, written=2000), usage(20, read=2000), usage(20, read=2000)]
    cost = input_cost(run, "claude-sonnet-5-5")

    read = PRICES["claude-sonnet-5-5"].cache_read
    expected = (60 * base + 2000 * base * 1.25 + 4000 * read) / 1e6
    assert cost.with_cache == pytest.approx(expected)
    assert cost.without_cache == pytest.approx(6060 * base / 1e6)
    assert cost.saved_percent > 50  # three questions already more than halve input cost


def test_single_request_with_a_write_costs_more_than_no_cache():
    cost = input_cost([usage(20, written=2000)], "claude-sonnet-5-5")
    assert cost.with_cache > cost.without_cache  # the 1.25x write only pays off on reuse
    assert cost.saved_percent < 0


def test_cache_reads_are_cheaper_than_input_for_every_model():
    for price in PRICES.values():
        assert price.cache_read < price.input


@pytest.mark.parametrize(
    ("usages", "expected"),
    [
        ([usage(2000)], None),  # one request: nothing to judge yet
        ([usage(20, written=2000), usage(20, read=2000)], None),  # working
        ([usage(2000), usage(2000)], "Nothing was cached"),  # under the minimum
        ([usage(20, written=2000), usage(20, written=2000)], "never read"),  # silent invalidator
        ([usage(20, read=2000), usage(20, read=2000)], None),  # warm from an earlier run
    ],
)
def test_check_caching(usages, expected):
    warning = check_caching(usages)
    assert warning is None if expected is None else expected in warning


def test_input_cost_applies_the_long_prompt_tier():
    # One Haiku 5.5 request reading 150K cached tokens is a >100K prompt: the higher tier.
    from types import SimpleNamespace

    from day14_prompt_caching import input_cost

    u = SimpleNamespace(
        input_tokens=10, cache_creation_input_tokens=0, cache_read_input_tokens=150_000
    )
    cost = input_cost([u], model="claude-haiku-5-5")
    assert cost.with_cache == pytest.approx((10 * 0.50 + 150_000 * 0.05) / 1_000_000)
    assert cost.without_cache == pytest.approx(150_010 * 0.50 / 1_000_000)
