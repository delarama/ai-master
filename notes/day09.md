# Day 09 — Multiple tools & tool choice

**Script:** `day09_multiple_tools.py`

## What it shows
- Three tools (`market_value`, `vehicle_history`, `calculator`) in one **registry** of name → (definition, handler). The loop and dispatch never change when you add a tool.
- Claude picks tools from their **descriptions** and often calls independent ones **in parallel** (market value + history in the same turn), then follows up with the calculator.
- `dispatch()` returns JSON for structured results, and turns unknown tools or bad arguments (`TypeError`) into `is_error` results.
- `tool_choice` modes, compared side by side in the demo:

| `tool_choice` | Effect |
|---|---|
| `{"type": "auto"}` | Model decides; may call several tools per turn |
| `{"type": "auto", "disable_parallel_tool_use": true}` | At most one tool call per turn (more turns, easier to follow) |
| `{"type": "none"}` | No tools; answers from what it already knows |
| `{"type": "any"}` / `{"type": "tool", ...}` | **Rejected** by current models: steer with the prompt and descriptions instead |

## Takeaways
- Tool descriptions are routing instructions. "Use before judging whether a price is fair" does more than a clever system prompt.
- Return structured JSON from tools; the model reads it more reliably than prose or Python reprs.
- `none` is handy for a "final answer only" turn, or to compare answers with and without tools.
- The market and history data here are canned. Real tools would call APIs, and they'd need timeouts and the Day 07 retry logic.
