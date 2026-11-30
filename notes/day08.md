# Day 08 — Tool use: a single calculator tool

**Script:** `day08_tool_use.py`

## What it shows
- A tool is a **name + description + JSON schema**. The description is a prompt: say *when* to use it ("for every calculation").
- The loop: call → `stop_reason == "tool_use"` → run each `tool_use` block → send `tool_result` blocks (matched by `tool_use_id`) → repeat until `end_turn`.
- Append the **whole** `response.content` as the assistant turn (thinking blocks included), not just the text.
- When the model asks for several tools at once, return **all** results in **one** user message.
- Tool failures go back as `is_error: true` results; the model reads the error and usually fixes its call.

## Safety
The calculator never `eval()`s. It walks the `ast` and accepts only numbers and arithmetic operators, with a cap on exponents. Tool inputs come from the model, so treat them like user input.

## Takeaways
- Models are unreliable at exact arithmetic; tools turn "probably right" into "exactly right".
- Cap the number of turns so a confused loop can't run forever (and cost money).
- Format tool output for the model too: `19715.000000000004` invites a sloppy answer.
- Current models reject forced `tool_choice` (`any`/`tool`); steer with `auto` and the tool description.
