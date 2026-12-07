# Day 15 — Keyword retrieval (BM25) over local notes

**Script:** `day15_keyword_retrieval.py`

## What it shows
- **Chunking**: each note is split at its `##` headings, so a hit points at a section, not a whole file (`notes/day14.md#Gotchas`).
- **BM25** in about 40 lines of pure Python: `idf` makes rare words count more, `k1` gives repeated words diminishing returns, and `b` stops long sections winning just by being long.
- **Tokenizing matters**: dropping stop words and folding simple word forms (`crashed` → `crash`, `tools` → `tool`, `04` → `4`) fixed a real mis-ranking, where "why did day 4 crash?" first returned a generic section that merely contained "did" and "crash".
- **Grounded answering**: the top sections go to Claude fenced as `<source id="...">`. It must cite them, or say the notes don't cover the question. If nothing matches, the API isn't called at all.

## Where keyword search falls short
- **Synonyms**: "how much does Sonnet cost?" finds Day 14's pricing section but misses Day 05's price table, which says "price", not "cost".
- **Paraphrase and meaning**: "make it cheaper" won't match "caching". That's what embeddings or a query-rewriting step add later.

## Takeaways
- Start retrieval with BM25. It's fast, explainable (you can print why a chunk scored), and the baseline anything fancier must beat.
- Debug retrieval separately from generation: print the top hits before blaming the model.
- Test ranking on your **real** corpus with a few known question → section pairs; they're the seed of a retrieval eval (Days 18–19).
