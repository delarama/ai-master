# Track 2 recap — Tools & agents (Days 08–14)

## The arc
| Day | Idea | One-line lesson |
|---|---|---|
| 08 | Hand-written tool loop | `tool_use` → run → `tool_result` (matched by id) → repeat until `end_turn`. Never `eval` model input. |
| 09 | Several tools + `tool_choice` | Descriptions do the routing. `auto` / `none` only; current models reject forced choices. |
| 10 | SDK Tool Runner | `@beta_tool` builds schemas from type hints; the runner owns the loop. Learn it by hand once, then delegate. |
| 11 | Research agent | Ground every claim in what was actually read, fence untrusted text, and budget searches and fetches. |
| 12 | Vision | Images go before the question; check format and size (bytes **and** pixels) locally. |
| 13 | Documents + citations | Citations turn answers into checkable claims with page or char locations. |
| 14 | Prompt caching | Stable prefix first, breakpoint at its end, question last. Verify with `usage`. |

## Patterns that kept coming back
- **Untrusted in, untrusted out.** Tool inputs (from the model) and tool outputs (from the world) both need validating, escaping and fencing.
- **Agents must show their work.** Record calls, fetched pages and turns, and check the final answer against that record.
- **Cap everything.** Turns, searches, fetches, image size: every agent loop needs a ceiling.
- **Test the real thing offline.** A real SDK client on a mock HTTP transport exercises the SDK's own loop with no key and no network.

## Bugs this track surfaced
Overflow crashing the tool loop, `inf` and float noise reaching the model, a hard-coded year, citations of unread pages, a fence the page itself could close, an unchecked pixel limit, and a pipeline that hid a failing test. All are written up in [gotchas.md](gotchas.md).
