# ai-master

![CI](https://github.com/delarama/ai-master/actions/workflows/ci.yml/badge.svg)

A day-by-day, hands-on journey through practical AI engineering with the Claude API.
See [ROADMAP.md](ROADMAP.md) for the full plan.

| Track | Days | Status |
|---|---|---|
| 1. API fundamentals | 01–07 | ✅ complete ([recap](notes/track1-recap.md)) |
| 2. Tools & agents | 08–14 | ✅ complete ([recap](notes/track2-recap.md)) |
| 3. Retrieval & evaluation | 15–20 | ✅ complete ([recap](notes/track3-recap.md)) |
| 4. Shipping | 21–25 | ✅ complete ([recap](notes/track4-recap.md)) |

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ant auth login         # sign in with the Anthropic CLI (a Console account), or:
cp .env.example .env   # paste an API key into .env instead
```

## Try it
Once signed in (or with a key in `.env`):
```bash
python day25_negotiation_coach.py                 # the capstone: a coach with tools, memory and guardrails
python day21_cli.py ask 'Is $17,500 fair for a 2018 Civic with 92,000 km?'
python day24_observability.py --serve             # the HTTP API (Days 22-23) with tracing; docs at /docs
python day24_observability.py --report            # what your calls cost, from logs/usage.jsonl
```
Every script also runs as a test without a key: `make check` drives each demo against a signature-checked fake.

## Development
```bash
make install   # runtime + dev dependencies
make check     # ruff lint + format check, mypy, pytest with a 95% coverage floor (no API key needed)
make push      # run make check, then push only if it passed
```
Shared setup lives in [`common.py`](common.py) and all model prices in [`pricing.py`](pricing.py). Before writing a new script, check `common.py` for:
- `make_client()` and `friendly_api_errors()`: a client from any SDK credential, and readable errors instead of tracebacks.
- `final_answer()` and `stop_warning()`: the reply's text, flagged when it was cut off or refused.
- `parsed_or_raise()`: structured output, or a clear error when nothing was parsed.
- `fence()`: wrap untrusted text in tags it can't close.
- `require_text()`: refuse blank input before it's wrapped in a prompt and billed.
- `append_line()`: append to a JSONL log without gluing onto a line a crash cut off.
- `write_atomic()`: replace a file all at once, so a crash never leaves half of it. Tests use [`tests/sdk_fake.py`](tests/sdk_fake.py), a fake client that keeps the real SDK's method signatures. CI runs lint, type checks and tests on every pull request.

Lessons from real bugs are collected in [notes/gotchas.md](notes/gotchas.md).

## Progress
| Day | Topic | Script | Notes |
|-----|-------|--------|-------|
| 01 | System prompts & first message | [`day01_first_message.py`](day01_first_message.py) | [notes](notes/day01.md) |
| 02 | Streaming responses | [`day02_streaming.py`](day02_streaming.py) | [notes](notes/day02.md) |
| 03 | Multi-turn conversations | [`day03_multiturn.py`](day03_multiturn.py) | [notes](notes/day03.md) |
| 04 | Effort, max_tokens & stop sequences | [`day04_sampling_params.py`](day04_sampling_params.py) | [notes](notes/day04.md) |
| 05 | Token counting & cost estimation | [`day05_token_costs.py`](day05_token_costs.py) | [notes](notes/day05.md) |
| 06 | Structured JSON output with validation | [`day06_structured_output.py`](day06_structured_output.py) | [notes](notes/day06.md) |
| 07 | Error handling, retries & rate limits | [`day07_retries.py`](day07_retries.py) | [notes](notes/day07.md) |
| 08 | Tool use: calculator tool | [`day08_tool_use.py`](day08_tool_use.py) | [notes](notes/day08.md) |
| 09 | Multiple tools & tool choice | [`day09_multiple_tools.py`](day09_multiple_tools.py) | [notes](notes/day09.md) |
| 10 | Tool Runner / agentic loop | [`day10_tool_runner.py`](day10_tool_runner.py) | [notes](notes/day10.md) |
| 11 | Research agent (mocked web tools) | [`day11_research_agent.py`](day11_research_agent.py) | [notes](notes/day11.md) |
| 12 | Vision: describe & extract from images | [`day12_vision.py`](day12_vision.py) | [notes](notes/day12.md) |
| 13 | PDF / document input with citations | [`day13_documents.py`](day13_documents.py) | [notes](notes/day13.md) |
| 14 | Prompt caching for long context | [`day14_prompt_caching.py`](day14_prompt_caching.py) | [notes](notes/day14.md) |
| 15 | Keyword retrieval (BM25) over notes | [`day15_keyword_retrieval.py`](day15_keyword_retrieval.py) | [notes](notes/day15.md) |
| 16 | Chunking strategies, measured | [`day16_chunking.py`](day16_chunking.py) | [notes](notes/day16.md) |
| 17 | RAG pipeline: query expansion, fusion, verified citations | [`day17_rag_pipeline.py`](day17_rag_pipeline.py) | [notes](notes/day17.md) |
| 18 | LLM-as-judge: rubric, bias check, calibration | [`day18_llm_judge.py`](day18_llm_judge.py) | [notes](notes/day18.md) |
| 19 | Regression evals: golden set, samples, baseline diff | [`day19_regression_evals.py`](day19_regression_evals.py) | [notes](notes/day19.md) |
| 20 | Prompt iteration log with confidence intervals | [`day20_prompt_iteration_log.py`](day20_prompt_iteration_log.py) | [notes](notes/day20.md) |
| 21 | CLI wrapper: stdin, JSON, exit codes, dry run | [`day21_cli.py`](day21_cli.py) | [notes](notes/day21.md) |
| 22 | FastAPI endpoint: validation, auth, honest status codes | [`day22_fastapi_endpoint.py`](day22_fastapi_endpoint.py) | [notes](notes/day22.md) |
| 23 | SSE streaming: error timing, terminal events, disconnects | [`day23_sse_streaming.py`](day23_sse_streaming.py) | [notes](notes/day23.md) |
| 24 | Observability: JSON logs, trace ids, per-attempt usage, dashboard | [`day24_observability.py`](day24_observability.py) | [notes](notes/day24.md) |
| 25 | Capstone: negotiation coach with tools, memory, guardrails, evals | [`day25_negotiation_coach.py`](day25_negotiation_coach.py) | [notes](notes/day25.md) |
