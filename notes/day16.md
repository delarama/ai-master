# Day 16 — Chunking strategies, measured

**Script:** `day16_chunking.py`

## What it shows
- **Four strategies as pure functions**, all with the same ~600-character budget so the comparison is fair:
  - **Fixed-size words** (90 words, 15 overlap): simple, blind to structure. The overlap means a fact cut at one window's edge appears whole in the next.
  - **Sentence packing**: whole sentences packed up to the limit. It never cuts mid-sentence, but it happily glues the end of one section to the start of the next.
  - **Recursive splitting**: try the coarsest boundary first (`## ` section, blank line, line, sentence, word) and only cut finer where a piece is still too big. Small neighbours are re-packed so you don't get one-line fragments.
  - **Headings + context header**: Day 15's sections, oversized ones split recursively, and every chunk prefixed with `[file title > heading]`.
- **Measuring instead of guessing**: five question → expected-phrase pairs over this repo's notes, BM25 from Day 15, and hit rate @3 (did a top-3 chunk contain the whole phrase?).
- **Contextual retrieval**: Claude writes a one-line blurb that situates a chunk in its document. The full document is the `cache_control` prefix (Day 14), so blurbing many chunks of one document pays full price for it only once.

## Results on this repo's notes (17 files, this one excluded)
| strategy | chunks | mean chars | max chars | hit@3 |
|---|---:|---:|---:|---:|
| fixed-size words | 60 | 505 | 669 | 80% |
| sentence packing | 55 | 480 | 600 | 60% |
| recursive | 72 | 367 | 598 | 60% |
| headings + context | 79 | 388 | 664 | 80% |

- "How long does a cached prompt stay cached?" was missed by every strategy except fixed-size windows. The answer bullet says "TTL" and "entries", so the query shares few words with it. That is a vocabulary problem, not a chunking one: the next fix is query rewriting or embeddings, not a better splitter.
- "Is the calculator tool safe from code injection?" was found **only** with the context header. The bullet that answers it never says "calculator tool"; the header `Day 08 — Tool use > ...` does.
- Five questions is a smoke test, not a benchmark: one question is 20 points. Grow the set before trusting small differences (Days 18–19).

## Gotchas
- **The write-up contaminated the eval.** These notes quote the eval questions word for word, and once they were in `notes/`, their chunks outranked the real answers: "headings + context" fell from 80% to 60%. The eval corpus now excludes this file. Test sets leak into corpora quietly; check for it.
- An eval phrase that no longer exists in the corpus makes the eval silently measure nothing. A test now fails if a note is reworded under an eval case.
- Splitting on `". "` naively moves each period to the start of the next chunk. Keep visible separators with the piece they belong to.
- Context headers push chunks slightly over the size budget (max 664 vs 600). Budget for the header if a hard token limit matters.

## Takeaways
- Respect the document's own structure first (headings, paragraphs), and cut finer only when you have to.
- A chunk should still make sense when read alone. A short header with the title and section is the cheapest way to get there.
- Pick a strategy with numbers from your own corpus, and look at the misses: they tell you whether to fix chunking, the query, or the retriever.
