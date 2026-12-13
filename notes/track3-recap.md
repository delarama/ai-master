# Track 3 recap — Retrieval & evaluation (Days 15–20)

## The arc
| Day | Idea | One-line lesson |
|---|---|---|
| 15 | BM25 keyword retrieval | Start with a transparent baseline; print *why* a chunk scored before blaming the model. |
| 16 | Chunking strategies | Measure strategies on your own corpus. Headings plus a context header beat blind windows. |
| 17 | RAG pipeline | Query rewrites fix vocabulary misses; fuse ranks with RRF; verify citations against what was sent. |
| 18 | LLM-as-judge | A judge is an instrument: rubric, reasoning first, both orders for A/B, calibrate with kappa. |
| 19 | Regression evals | Golden set, several samples, saved baseline, per-case diff. A fixed average can hide a broken case. |
| 20 | Iteration log | Hypothesis first, prompt hash, measured rate with an interval, append-only record. |

## Patterns that kept coming back
- **Measure, then change.** Every day in this track ended with a number, and several numbers overturned the first guess (Day 16's write-up even contaminated its own eval).
- **Deterministic checks first, judges second.** Exact phrases and regexes are free and stable; an LLM judge is for what rules can't express, and it must be calibrated.
- **Small samples lie.** Five eval questions or twelve outputs move 20 points on a single result. Report intervals and grow the set before trusting small differences.
- **Fence everything you didn't write**, including your own notes. Track 3 found the same delimiter-escape bug in three places and ended with one shared `common.fence()`.

## Bugs this track surfaced
An eval write-up leaking into the eval corpus, a source tag inside the notes faking a second source, an oversized hit emptying the context, over-budget chunks passing citation checks, a duplicated judge score silently overwriting a low one, an unescaped `<ad>` fence in the injection test suite, and eval files whose typos only failed mid-run. All are written up in [gotchas.md](gotchas.md).
