# Day 14 — Prompt caching for long context

**Script:** `day14_prompt_caching.py`

## What it shows
- A long handbook goes in the `system` prompt with `"cache_control": {"type": "ephemeral"}` on its block; the question goes **last**, in `messages`.
- Request 1 **writes** the handbook to the cache; requests 2+ **read** it. `response.usage` reports both: `cache_creation_input_tokens`, `cache_read_input_tokens`, and `input_tokens` (the uncached rest).
- `input_cost()` prices a run with and without caching. With three questions, input cost already drops by more than half on Sonnet 5.5.
- `check_caching()` warns when nothing was cached (prefix too short) or the cache was written but never read (something in the prefix keeps changing).

## How it's priced (as of 2026-11-03)
| | Multiplier on base input price |
|---|---|
| Cache write (5-minute TTL) | 1.25× |
| Cache write (1-hour TTL) | 2× |
| Cache read | 0.05× on Sonnet 5.5 and Opus 5.5 ($0.10 / $0.20 per MTok), 0.025× on Fable 5.2, about 0.1× elsewhere |

A single request with a write costs **more** than no caching; it pays off from the second request on (with the 5-minute TTL).

## Gotchas
- **Prefix match**: one changed byte before the breakpoint (a timestamp, a random ID, reordered tools) and everything after it misses. Keep stable content first.
- **Minimum size**: prefixes under 512 tokens (current models) silently don't cache, with no error and `cache_creation_input_tokens: 0`.
- **TTL**: entries live 5 minutes from the start of the last request that used them; each hit refreshes the timer.
- **Parallel requests** with the same prefix all pay full price, because a cache entry is only readable after the first response starts streaming.
- **Verify continuously**: caching fails silently (the bill just goes up), so check the usage fields after every prompt-assembly change.
