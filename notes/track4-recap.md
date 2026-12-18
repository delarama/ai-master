# Track 4 recap — Shipping (Days 21–25)

## The arc
| Day | Idea | One-line lesson |
|---|---|---|
| 21 | CLI | Exit codes, `--json` and `--dry-run` make a prompt scriptable; refuse flag combinations that silently do nothing. |
| 22 | HTTP endpoint | Validate before you pay, map upstream failures to statuses callers can act on, never forward upstream text. |
| 23 | SSE streaming | Errors before the first byte are statuses, after it they're events; always end with `done` or `error`. |
| 24 | Observability | Trace per attempt at the HTTP layer (retries hide otherwise), one id everywhere, log numbers not text. |
| 25 | Capstone | Tools, durable memory and evals in one agent, with guardrails as tool errors the model must fix. |

## Patterns that kept coming back
- **The failure path is the product.** Most of this track's code and tests are about what happens when something goes wrong: a missing key, an overload, a disconnect, a cut-off answer, a leaky reply.
- **Run the real thing once.** Two Day 22 bugs (a `SystemExit` that could kill the server, a 500 where a 422 belonged) only appeared against real uvicorn. Day 23's streaming was confirmed by timing chunks on the wire.
- **Rules in code, not in prompts.** Day 25's budget guardrail, Day 22's input limits and Day 24's "never log text" are all enforced and tested, not requested.
- **Observability must not break what it observes.** A failing log sink, an unpriced model or a malformed body is logged and swallowed, never raised into the request.

## Bugs this track surfaced
A `SystemExit` inside a server, dependencies running before body validation, a whitespace-only ad passing `min_length`, an empty 200 summary, a stream with no terminal event, an SSE parser resetting ids against the spec, extra log fields overwriting `level`, a usage log unreadable by older code, silent 500s with nothing logged, and an amount parser reading `.00` as $0. All are in [gotchas.md](gotchas.md).

## The course, end to end
25 days, from a first `messages.create` to a traced, tested agent with memory and guardrails. Every script runs offline in CI against signature-checked fakes or the real SDK over a mock transport; the next step is real-key baselines for the eval suites (Days 19, 25).
