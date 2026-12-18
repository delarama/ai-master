# Gotchas log

Real bugs and surprises hit while building this repo, so they're not repeated.

| # | Gotcha | Where it bit | Fix |
|---|---|---|---|
| 1 | `temperature` / `top_p` / `top_k` are removed on current Claude models, and the SDK's `messages.create()` no longer accepts them. | Day 04 would have crashed on a real run. | Use `output_config={"effort": ...}` to trade quality for cost. |
| 2 | A plain `MagicMock` client accepts **any** keyword, so tests passed while the real call was invalid. | Day 04 tests stayed green. | Two layers: `mypy` checks direct calls against the SDK's type hints before anything runs (it flags `temperature=` in a `create()` call), and `tests/sdk_fake.fake_client()` (`create_autospec`) catches what static checks can't see, like Day 04's `**kwargs` dict. |
| 3 | Thinking tokens count toward `max_tokens`. A low cap returns cut-off or **empty** text. | Days 01–05 used `max_tokens=500`. | Shared `DEFAULT_MAX_TOKENS = 4000` in `common.py`. |
| 4 | A reply can have no text (refusal, or `max_tokens` hit during thinking). Saving an empty assistant message breaks every later request. | Day 03 chat history. | Roll back the user turn when the reply is empty. |
| 5 | `response.content[0]` isn't always text; thinking blocks can come first. | Day 01 printed `content[0].text`. | `common.response_text()` joins only `text` blocks. |
| 6 | `anthropic.Anthropic()` doesn't fail when the API key is missing; the error only shows up on the first call. | `make_client()` error never fired. | Check `ANTHROPIC_API_KEY` explicitly. |
| 7 | `count_tokens` only counts **input**; output cost has to be estimated. | Day 05 estimates. | Budget with an assumed reply length, then price real `usage`. |
| 8 | Tool inputs come from the model, so `eval()` on them is arbitrary code execution. | Day 08 calculator. | Walk the `ast` and allow only numbers and arithmetic operators. |
| 9 | An exception inside a tool ends the whole conversation unless you catch it. `1e308 ** 2` raised `OverflowError`. | Day 08 tool loop. | Catch failures in the tool runner and return `is_error: true` results; the model can retry. |
| 10 | Floats leak noise (`19715.000000000004`) and `inf` into tool results, and the model repeats them. | Day 08 results. | Format numbers (`:.12g`) and reject non-finite values. |
| 11 | A hard-coded "current year" makes results silently wrong a year later. | Day 09 depreciation. | Use `date.today()`, injectable for tests. |
| 12 | GitHub occasionally starts **no** CI run for a push, and a `pull_request` run that never existed can't be re-run. | Day 10's PR sat unmerged. | `workflow_dispatch` in CI for a manual start; automation checks that a run exists before waiting on it. |
| 13 | Agents cite pages they only saw as a search snippet, or never saw at all. | Day 11 research agent. | Record what was fetched and check each `[url]` citation against it. |
| 14 | Fetched text can contain your own delimiter (`</untrusted_page>`) and escape the "untrusted" fence. | Day 11 page fencing. | Escape tag-like text inside fenced content and encode attribute values. |
| 15 | `pytest -q \| tail -1 && git commit` commits even when tests fail: a pipeline's exit status is the **last** command's (`tail`), not pytest's. | One upkeep commit landed with a failing test. | `set -o pipefail` in scripts, or use `make check`, which fails properly. |
| 16 | The API rejects images over 8000 px per side, but a small file can still be that big. | Day 12 checked bytes, not pixels. | Read width/height from the file header (`image_size()`) and check both limits locally. |
| 17 | `make check ...; git push` pushes even when the check fails: `;` ignores the exit status. | A Day 15 commit was pushed with a failing test. | `make push`, which only pushes when `make check` passes (verified with a deliberately failing test). |
| 18 | A ranking test on a **growing** corpus can break when new notes legitimately match better. Day 15's own notes quoted the test question. | Day 15 retrieval tests. | Phrase ranking queries so only one source can answer them; treat them as a small retrieval eval. |
| 19 | An eval's own write-up quoted the eval questions, and once it sat in the corpus it outranked the real answers (hit@3 dropped from 80% to 60%). | Day 16 chunking eval. | Exclude the write-up from the eval corpus (`EVAL_EXCLUDES`), with a test. Watch for test sets leaking into the data they measure. |
| 20 | `float()` happily parses `"inf"` and `"nan"`, so a server header can make `time.sleep()` crash, and a valid but huge `retry-after` hangs a script for an hour. | Day 07 retries. | Reject non-finite and negative values, and fail fast when the server asks for more than `max_wait`. |
| 21 | A size check that only knows some formats silently passes the rest. Day 12's 8000 px check returned `None` for every WebP and for lossless JPEGs. | Day 12 vision. | Parse every format you accept (PNG, GIF, all JPEG frame types, WebP), with a test per format. |
| 22 | Your own notes can contain your prompt's delimiters. `notes/day15.md` quotes `<source id="...">`, so a retrieved chunk could look like it held a second source. | Days 15 and 17 retrieval. | Escape delimiter-like text in every fenced chunk (`fence_source`), not just in text from the web. |
| 23 | "Retrieved" isn't "shown to the model". Chunks dropped by the context budget could still be cited and pass verification. | Day 17 citation check. | Verify citations against the chunks actually sent (`RagResult.sent`). |
| 24 | Turning a list into a dict silently drops duplicates. A judge that scored `correct` twice (1, then 5) kept only the 5. | Day 18 judge verdicts. | Compare the dict's length with the list's and reject duplicates, like any other malformed verdict. |
| 25 | The fencing fix was copied, not shared: Day 19 wrapped ads in `<ad>` tags without escaping, in the suite meant to test injection resistance. | Day 19 regression evals. | One `common.fence()` used everywhere text is wrapped in tags, with tests; a new day can't forget the escaping. |
| 26 | A pass rate is only comparable over the same cases. Dropping a failing case from the suite took a logged run from 3/6 to 3/3 ("+50 pts") without changing the prompt. | Day 20 iteration log. | Compare case sets before rates; mark runs with missing or new cases as not comparable and list what's missing. |
| 27 | `usage.input_tokens` excludes cached tokens, which come back as `cache_creation_input_tokens` and `cache_read_input_tokens`. Pricing only input and output made a request reading 100K cached tokens look nearly free. | Day 21 `--json` cost (and two other copies of the same formula). | One `pricing.usage_cost()` that prices all four token kinds, used everywhere. |
| 28 | FastAPI resolves dependencies before it validates the body, so a dependency that builds the client turned a bad request into a 500 when the server key was missing. And `make_client()`'s `SystemExit` could stop the whole server. | Day 22 smoke test against a real uvicorn. | Inject a lazy factory, called only after validation; turn `SystemExit` into a 500. Build the client once and reuse it, without caching a failed build. |
| 29 | In SSE a blank line ends an event, and model text can contain blank lines, so raw text in `data:` can cut its own event short or forge `event: done`. And once the first byte is sent, the status code is fixed at 200. | Day 23 streaming endpoint. | JSON-encode every payload. Open the upstream stream before returning the response, so early errors keep real statuses, and end every stream with `done` or `error`. |
| 30 | The SDK retries 429/5xx silently, so timing `messages.create()` shows one slow success where the wire saw an overload and a retry. | Day 24 usage tracing. | Record each attempt with httpx event hooks on the SDK's HTTP client. Don't read streamed bodies in the hook (that consumes them), and never let the recorder break the call. |
| 31 | A rule in the system prompt ("never reveal the walk-away price") is a hope, not a guarantee. And the amount check meant to enforce it read `16,500.00` as two amounts. | Day 25 negotiation coach. | Make the model answer through a tool that runs the check in code and raises, so the Tool Runner hands the error back and the model must fix it. Test the parser on every format a person writes money in. |
| 32 | Load, change, save is a lost update when two sessions share a file: the second save silently erased the first one's offers. | Day 25 deal memory. | Version every save and refuse to write over a newer version (`StaleDealError`); the caller reloads and reapplies. |

## Habits that came out of this
- Check `stop_reason` before trusting a reply.
- Mock at the boundary, but keep the boundary's real shape (autospec).
- Keep prices, model IDs and limits as dated constants in one place.
- Treat everything a model sends to a tool as untrusted input, and never let a tool crash the loop.
- Treat everything a tool brings back from outside as untrusted too, and make sure it can't break out of its fence.
- Verify an agent's claims against its own record of what it did.
