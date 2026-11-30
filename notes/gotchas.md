# Gotchas log

Real bugs and surprises hit while building this repo, so they're not repeated.

| # | Gotcha | Where it bit | Fix |
|---|---|---|---|
| 1 | `temperature` / `top_p` / `top_k` are removed on current Claude models, and the SDK's `messages.create()` no longer accepts them. | Day 04 would have crashed on a real run. | Use `output_config={"effort": ...}` to trade quality for cost. |
| 2 | A plain `MagicMock` client accepts **any** keyword, so tests passed while the real call was invalid. | Day 04 tests stayed green. | `tests/sdk_fake.fake_client()` uses `create_autospec` on the real client, so bad arguments raise `TypeError`. |
| 3 | Thinking tokens count toward `max_tokens`. A low cap returns cut-off or **empty** text. | Days 01–05 used `max_tokens=500`. | Shared `DEFAULT_MAX_TOKENS = 4000` in `common.py`. |
| 4 | A reply can have no text (refusal, or `max_tokens` hit during thinking). Saving an empty assistant message breaks every later request. | Day 03 chat history. | Roll back the user turn when the reply is empty. |
| 5 | `response.content[0]` isn't always text; thinking blocks can come first. | Day 01 printed `content[0].text`. | `common.response_text()` joins only `text` blocks. |
| 6 | `anthropic.Anthropic()` doesn't fail when the API key is missing; the error only shows up on the first call. | `make_client()` error never fired. | Check `ANTHROPIC_API_KEY` explicitly. |
| 7 | `count_tokens` only counts **input**; output cost has to be estimated. | Day 05 estimates. | Budget with an assumed reply length, then price real `usage`. |
| 8 | Tool inputs come from the model, so `eval()` on them is arbitrary code execution. | Day 08 calculator. | Walk the `ast` and allow only numbers and arithmetic operators. |
| 9 | An exception inside a tool ends the whole conversation unless you catch it. `1e308 ** 2` raised `OverflowError`. | Day 08 tool loop. | Catch failures in the tool runner and return `is_error: true` results; the model can retry. |
| 10 | Floats leak noise (`19715.000000000004`) and `inf` into tool results, and the model repeats them. | Day 08 results. | Format numbers (`:.12g`) and reject non-finite values. |

## Habits that came out of this
- Check `stop_reason` before trusting a reply.
- Mock at the boundary, but keep the boundary's real shape (autospec).
- Keep prices, model IDs and limits as dated constants in one place.
- Treat everything a model sends to a tool as untrusted input, and never let a tool crash the loop.
