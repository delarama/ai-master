# Day 20 — A prompt iteration log with measured results

**Script:** `day20_prompt_iteration_log.py` · **Log:** `evals/iteration_log.jsonl` (created on the first `--record`)

## The problem
Prompt work goes in circles without a record. You tweak, it "feels better", you tweak back, and a week later nobody knows which wording produced which result. The log makes each attempt a dated, measured, comparable entry.

## What each entry holds
- **Hypothesis, written before the run.** `--record` refuses to run without `--hypothesis`, so the result can prove you wrong instead of being explained afterwards.
- **The prompt's SHA-256 (10 chars).** "v2" is a name that can be edited; the hash ties every number to exact wording.
- **Day 19's suite results**: passes out of samples, per-case rates, plus model, sample count, and tokens summed from each reply's `usage`.
- **Cost**, priced with `pricing.py`, so "better" can be weighed against "more expensive".

## Reading the table
`render()` prints the log as Markdown, each run compared with the one before:

| column | meaning |
|---|---|
| pass rate (95% CI) | e.g. `9/12 = 75% (47%–91%)`: the Wilson interval shows how far the rate could move by chance |
| Δ vs previous | change in percentage points; *(within noise)* when the two intervals overlap |
| regressions | cases that passed before and don't now (Day 19's per-case rule) |

## Why the interval matters
With 4 cases × 3 samples = 12 outputs, a run at 75% has a 95% interval of 47–91%. A "big" jump from 50% to 75% overlaps completely and is flagged *within noise*. Only something like 0/30 → 30/30 is clearly distinguishable. Overlapping intervals is a conservative test: it misses some real improvements, but when it says "distinguishable", believe it. To shrink the interval, add cases or samples, not adjectives to the prompt.

## No results logged yet
Every number in the log has to come from a real API run, so no entries are committed. Start with:

```bash
python day20_prompt_iteration_log.py --prompt v1 --hypothesis "Baseline: a one-line instruction alone" --record
python day20_prompt_iteration_log.py --prompt v2 --hypothesis "Spelling out fields, length, no-price wording and untrusted input fixes no-price and injection" --record
```

Without `--record` it's a dry run: the result is shown at the end of the table but not saved.

## Takeaways
- Write the hypothesis first; a log of numbers without expectations can't teach you anything.
- Identify prompts by content hash, not by name.
- Report uncertainty with every rate. If the interval is wide, the next step is more data, not another tweak.
- Keep the log append-only. Bad runs are part of the record.
