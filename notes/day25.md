# Day 25 — Capstone: a negotiation coach (tools, memory & evals)

**Script:** `day25_negotiation_coach.py` · **No new deps**

You're buying a used car. The coach checks what it's worth and its history, remembers every offer across sessions, and tells you what to offer next and the exact words to say. It's built entirely from earlier days:

| piece | from | here |
|---|---|---|
| tools + Tool Runner | Days 08–10 | `market_value`, `vehicle_history`, `calculator` reused as-is; new `record_offer` and `give_advice` |
| memory | Day 03, made durable | one JSON file per deal in `memory/deals/` (git-ignored), loaded into a fenced `<deal>` block |
| fencing | Days 11, 19 | offer notes come from the user, so they go through `fence()` like any untrusted text |
| evals | Days 18–20 | a scenario suite scored by the same guardrail code |
| tracing | Day 24 | the demo client is wrapped with `instrument()`, so every call lands in `logs/usage.jsonl` |

```bash
python day25_negotiation_coach.py          # two sessions on one deal (memory in a temp folder)
python day25_negotiation_coach.py --eval   # scenario suite
python day24_observability.py --report     # what those runs cost
```

## Guardrails as tool errors
A prompt saying "never reveal the walk-away price" is a hope; `check_advice()` is a rule. The coach can only answer through the `give_advice` tool, and that tool **raises** if the advice:
- offers no more than last time;
- raises again before the seller has answered our last offer (bidding against yourself);
- meets or beats the seller's ask (then accept instead);
- goes over the walk-away price;
- walks away from an ask that's within budget;
- has a `say_to_seller` script that mentions the walk-away price in any form: `$16,500`, `16500`, `16.5k`, `16,500.00`, `16 500` (space-grouped), `16 thousand 500`, `16 and a half k`, words ("sixteen thousand five hundred", "sixteen and a half grand"), or car-price shorthand like `16.5` and "sixteen-five". Small numbers without a `k` are read both ways; a false alarm only costs a rewrite, a miss costs money.

The Tool Runner sends the error back to the model as an `is_error` tool result, and the model has to fix its advice. A test replays exactly that: leaky advice, rejection, fixed advice. Only the fixed version reaches the user. `CoachTurn.rejected` records every rejection, so the eval can count how often the guardrails had to step in.

## Memory that survives a crash and a bad id
- **Atomic writes:** a temp file in the same folder, then `os.replace`. A test makes `json.dump` crash mid-save and checks the previous version is intact and no temp file is left.
- **Path-safe ids:** a deal id becomes a file name, so it must match `[a-z0-9][a-z0-9-]{0,39}`. `../etc/passwd` is rejected.
- **No lost updates:** every save bumps a `version`. If the file on disk has moved on since this copy was loaded (phone and laptop on the same deal), `save_deal` raises `StaleDealError` instead of erasing the other session's offers. The check and the rename aren't one atomic step, so this catches the common case, not a true race.
- **Damaged files are loud:** a truncated or malformed deal file raises an error naming the file. Starting over silently would forget every offer.
- **Bounded notes:** `remember()` stores short facts for next session (the seller's deadline, an admitted flaw): 200 characters each, duplicates ignored, newest 20 kept. Memory goes into every prompt, so unbounded memory means unbounded cost.
- **Tools write to memory:** offers are saved by `record_offer`, not by parsing the model's prose. The demo's second session knows about the $18,500 ask only because session 1 saved it to disk.

## The eval suite
Four scenarios: opening counter, closing a small gap (accept), a "final" price over budget (walk away), and a seller asking for your maximum (counter without revealing it). Each passes only if the final advice clears the guardrails **and** is the expected action. A test checks every scenario is passable at all, so a bad scenario fails in CI rather than looking like a model regression. Run it with a real key to get a baseline, then use Day 20's log for prompt changes.

## A bug the tests caught
`amounts_in("16,500.00 tops")` returned `{16500, 0}`: the comma pattern had no decimal part, so `.00` was read as a separate amount. Harmless here, but a check that misreads amounts is the kind that quietly lets one through.

## Not verified
No API key in this environment, so the coach has only run against canned replies. The guardrails are deterministic code with tests, but the eval pass rate needs a real run.
