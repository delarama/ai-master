# Track 1 recap — API fundamentals (Days 01–07)

## The arc
| Day | Idea | One-line lesson |
|---|---|---|
| 01 | First message & system prompts | The system prompt sets the role and hidden rules; the user turn sets the task. Keys live in `.env`. |
| 02 | Streaming | Stream whenever a person is waiting. It changes perceived latency, not cost. |
| 03 | Multi-turn conversations | The whole history is billed again every turn; anything that must persist belongs in `system`. |
| 04 | Effort, max_tokens & stop sequences | Check `stop_reason` before trusting output; tune effort per task; stop sequences bound output cheaply. |
| 05 | Token counting & costs | Output costs 5× input. You can count input in advance but only estimate output. Keep prices in one dated table. |
| 06 | Structured output | Schema-valid isn't correct: the schema fixes the shape, and business rules still need code. |
| 07 | Errors, retries & rate limits | Catch errors most-specific-first; total wall time is timeout × attempts plus backoff. |

## Patterns that kept coming back
- **Trust `stop_reason`, not the text.** A cut-off or empty reply looks like an answer until you check why it stopped. Every later day checks it, from Day 10's agents to Day 23's `done` event.
- **The SDK moved under us.** `temperature` and friends are gone on current models, and a plain `MagicMock` happily accepted them. That led to `tests/sdk_fake.py`'s signature-checked fakes, used in every test since.
- **Cost is a design input.** History growth (Day 03), output pricing (Day 05) and retries (Day 07) all show up on the bill; `pricing.py` became the one place prices live.
- **Shared helpers beat copies.** `response_text`, `make_client` and `stop_warning` started here and are imported by every later day.

## Bugs this track surfaced
Gotchas 1–7 in [gotchas.md](gotchas.md):
- removed sampling parameters;
- mocks that accept anything;
- thinking tokens eating `max_tokens`;
- replies with no text that broke chat history;
- `content[0]` not being text;
- a client that only fails on its first call when the key is missing;
- `count_tokens` counting input only.
