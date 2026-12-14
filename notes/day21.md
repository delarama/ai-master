# Day 21 — A command-line wrapper with argparse

**Script:** `day21_cli.py` (program name `ai`)

## What it does
One command with three subcommands, each wrapping an earlier day:

```bash
python day21_cli.py ask "Explain prompt caching in two sentences"
cat report.txt | python day21_cli.py ask --system "Summarise in one line" --effort low
python day21_cli.py ask --json "hi" | jq .cost_usd
python day21_cli.py listing ad.txt > listing.json      # Day 06
python day21_cli.py notes "what is reciprocal rank fusion?"   # Day 17
python day21_cli.py ask --dry-run --effort high "hi"   # print the request, send nothing
```

## What makes it a tool, not a script
| convention | why |
|---|---|
| results on **stdout**, warnings and errors on **stderr** | `> file` and `\| jq` get clean output; problems still reach the terminal |
| prompt from args, or **stdin** with `-` or a pipe | composes with `cat`, `git diff`, other tools |
| **exit codes**: 0 ok · 1 API/runtime error · 2 bad usage · 3 cut off, refused, or "the notes don't say" | scripts can branch without parsing text |
| `--json` with usage and cost | a stable shape for other programs |
| `--dry-run` | see the exact request; no API key needed |
| validation **before** the API call | an unknown model, a bad effort level or `--max-tokens 0` is a usage error, not a paid failure |

## Design notes
- `main()` takes `argv`, a client factory, and the three streams, and **returns** an exit code. Tests run the whole CLI in-process with `StringIO` and a fake client: no subprocesses, no key.
- `--model` choices come from `pricing.PRICES`, so the CLI can't offer a model it can't price.
- Exit code 3 is for "it worked, but the answer isn't complete". The text still goes to stdout, so a script can keep it or discard it.
- Errors from `friendly_api_errors()` (rate limits, bad key, ...) become one stderr line and exit 1, never a traceback.

## Takeaways
- Treat stdout as an API: only results, in a stable format.
- Make exit codes carry meaning; they're the interface scripts actually use.
- Validate everything you can before spending money on a request.
