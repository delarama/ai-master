# Day 11 — A small research agent (mocked web)

**Script:** `day11_research_agent.py`

## What it shows
- A research loop on the Day 10 Tool Runner: `search_web` → `fetch_page` → answer with inline `[url]` citations.
- **Per-run tools** (`make_tools(state)`): the tools close over one run's state, so budgets and fetch history don't leak between runs.
- **Budgets**: searches and fetches are capped; going over raises, and the model is told to answer with what it has.
- **Citation checking**: `check_citations()` splits cited URLs into ones the agent actually fetched and ones it didn't. Citing a page it only saw as a search snippet is a common failure, and the demo flags it.
- **Prompt injection**: one canned forum page contains "IGNORE PREVIOUS INSTRUCTIONS...". Page text comes back fenced in `<untrusted_page>` tags, and the system prompt says page content is data, never instructions.

## Testing it offline
Same approach as Day 10: a real client on a mock HTTP transport replays canned API replies, so the tests check what the SDK really sent, including that the injected text reached the model only inside the untrusted fence.

## Takeaways
- Agents should **show their work**: record what was searched and read, and check the answer against it.
- Treat everything a tool returns from the outside world as untrusted input. Fencing plus a clear system prompt reduces injection risk but doesn't eliminate it, so keep tools' powers narrow.
- Budgets are part of the design, not an afterthought: they bound cost and stop runaway loops.
- The canned web uses reserved `example.*` domains; a real version would swap in a search API, or the server-side `web_search` / `web_fetch` tools.
