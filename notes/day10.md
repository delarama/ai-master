# Day 10 — Tool Runner: let the SDK drive the loop

**Script:** `day10_tool_runner.py`

## What it shows
- `@beta_tool` turns a typed function into a tool. The **schema comes from the type hints**, and the tool and argument **descriptions come from the docstring** (`Args:` section). No hand-written JSON schema.
- `client.beta.messages.tool_runner(model=..., tools=[...], messages=..., max_iterations=8)` runs call → tools → results → repeat for you.
- **Iterate** the runner to watch each assistant turn (here: which tools ran per turn), or call `.until_done()` for just the final message.
- A tool that **raises** is reported to the model as an `is_error` result, so the model can recover and the loop doesn't crash.
- Same pricing assistant as Day 09 with the same tool logic, but the loop code shrinks to a few lines.

## Testing it offline
The tests build a **real** `anthropic.Anthropic` client on an `httpx2.MockTransport` that replays canned API replies. That exercises the SDK's actual loop, parallel tool execution and `tool_result` formatting, not a mock of it.

## Hand-written loop vs Tool Runner
| | Hand-written (Days 08–09) | Tool Runner |
|---|---|---|
| Code to maintain | The whole loop | Just the tools |
| Schemas | Hand-written JSON | Generated from type hints |
| Control | Total | Per-turn via iteration, `append_messages`, `set_messages_params` |
| Use when | You need unusual control flow, or no beta dependency | Most tool-using apps |

## Takeaways
- Learn the loop by hand once (Day 08), then let the runner own it.
- Type hints and docstrings become API documentation the model reads, so write them carefully.
- Keep `max_iterations` set; an agent that loops forever still costs money.
- `max_iterations` stops the runner even mid-task: if the final message's `stop_reason` is `tool_use`, there is no answer, so the script says the turn limit was hit instead of printing nothing.
