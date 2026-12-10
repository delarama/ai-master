# Day 17 — A simple RAG pipeline over this repo's notes

**Script:** `day17_rag_pipeline.py`

## The pipeline
1. **Expand**: Claude rewrites the question into up to three keyword-style queries (structured output, `effort: low`). The original question is always kept first, and blank or repeated rewrites are dropped.
2. **Retrieve**: BM25 (Day 15) runs once per query over chunks made by Day 16's best strategy (headings + context header). The ranked lists are merged with **reciprocal rank fusion**.
3. **Generate**: Claude answers from the fenced chunks only, as a `RagAnswer` (`answerable`, `answer`, `sources`). If nothing was retrieved, the API isn't called.
4. **Verify**: every cited source id is checked against what was actually retrieved; anything else is reported as unverified.

## Reciprocal rank fusion in one line
`score(chunk) = Σ 1 / (60 + rank)` over every list it appears in. BM25 scores from different queries aren't on the same scale, but ranks are, so RRF merges them without any tuning. A chunk that several queries rank fairly high beats one that a single query ranks first.

## Does expansion help? (measured offline)
Using Day 16's five eval questions, with two hand-written rewrites standing in for Claude's:

| question | question alone | + rewrites |
|---|:---:|:---:|
| Why can't I set temperature any more? | ✅ | ✅ |
| How should a retry pick its wait time? | ✅ | ✅ |
| Is the calculator tool safe from code injection? | ✅ | ✅ |
| How are injected instructions in web pages handled? | ✅ | ✅ |
| How long does a cached prompt stay cached? | ❌ | ✅ (`prompt cache TTL`) |

The one miss Day 16 blamed on vocabulary is fixed by a query that uses the notes' own word, "TTL". The rewrites here were written by hand to show the mechanism; the demo uses Claude's real rewrites, which vary from run to run.

## Gotchas
- `runpy` re-executes a script, so its Pydantic classes are new objects. The demo smoke test looked up canned outputs by class and got the wrong one; it now looks them up by class **name**.
- Structured output doesn't stop the model citing an id it never saw. Verify citations in code, not in the prompt.

## Takeaways
- Each stage is a plain function you can test alone: rewrites, fusion and citation checks need no API at all.
- Make "I can't answer" a field (`answerable`), so you can count how often it happens and test for it.
- Skip the generation call when retrieval finds nothing; it can only produce a polite "no idea" you pay for.
