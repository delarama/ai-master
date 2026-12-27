"""Day 15 — Embeddings-free keyword retrieval over local notes.

Retrieval-augmented answering in its simplest honest form: no vector database,
no embeddings, just BM25, the classic keyword-ranking formula behind most
search engines, over this repo's own `notes/*.md`.

1. **Chunk**: split each note into sections at its `##` headings.
2. **Index**: count terms per section (lowercased, stop words dropped).
3. **Search**: score sections with BM25: rare query words count for more,
   repeated words help with diminishing returns, long sections don't win just by
   being long.
4. **Answer**: send the top sections to Claude, labelled with their source, and
   ask for an answer that cites them, or says the notes don't cover it.

Keyword search misses synonyms ("cost" vs "price"), but it's fast, transparent
and debuggable, and a strong baseline that fancier retrieval has to beat.

Usage:
    python day15_keyword_retrieval.py "why did day 4 crash?"
"""

import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import anthropic

from common import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    fence,
    final_answer,
    friendly_api_errors,
    make_client,
)

NOTES_DIR = Path(__file__).resolve().parent / "notes"

STOP_WORDS = frozenset(
    "a an and are as at be but by can could did do does for from had has have how i if in "
    "into is it its not of on or should so than that the their then there these this to "
    "was we were what when where which who why will with would you your".split()
)


def normalize(word: str) -> str:
    """Fold simple word forms together so "crashed"/"crash" and "04"/"4" match.

    A final silent "e" is dropped too, so "cache", "cached" and "caching" all
    become "cach" (stripping "-ed"/"-ing" takes the "e" with it).
    """
    if word.isdigit():
        return word.lstrip("0") or "0"
    for suffix, min_len in (("ing", 7), ("ed", 6)):
        if len(word) >= min_len and word.endswith(suffix):
            return word[: -len(suffix)]
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]  # "tools" -> "tool", but keep "class", "access"
    if len(word) >= 5 and word.endswith("e") and not word.endswith("ee"):
        word = word[:-1]  # "cache" -> "cach", "images" -> "imag"; keep "three"
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers, stop words removed, simple word forms folded."""
    return [
        normalize(word)
        for word in re.findall(r"[a-z0-9_]+", text.lower())
        if word not in STOP_WORDS and (len(word) > 1 or word.isdigit())
    ]


@dataclass(frozen=True)
class Chunk:
    source: str  # e.g. "notes/day14.md#Gotchas"
    text: str


def split_sections(name: str, markdown: str) -> list[Chunk]:
    """One chunk per `##` section; the title and intro form their own chunk."""
    chunks = []
    seen: dict[str, int] = {}
    for part in re.split(r"(?m)^(?=## )", markdown):
        part = part.strip()
        if not part:
            continue
        heading = part.splitlines()[0].lstrip("# ").strip()
        # Source ids must be unique: citations name a chunk by id (Day 17 checks them).
        # A second "## Example" in the same note becomes "Example (2)".
        seen[heading] = seen.get(heading, 0) + 1
        if seen[heading] > 1:
            heading = f"{heading} ({seen[heading]})"
        chunks.append(Chunk(f"notes/{name}#{heading}", part))
    return chunks


def load_notes(notes_dir: Path = NOTES_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(notes_dir.glob("*.md")):
        chunks.extend(split_sections(path.name, path.read_text(encoding="utf-8")))
    return chunks


@dataclass
class BM25Index:
    """Okapi BM25 over pre-tokenized chunks. k1 caps term repetition; b normalises length."""

    chunks: list[Chunk]
    k1: float = 1.5
    b: float = 0.75
    _terms: list[Counter[str]] = field(init=False, repr=False)
    _lengths: list[int] = field(init=False, repr=False)
    _doc_freq: Counter[str] = field(init=False, repr=False)
    _avg_length: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._terms = [Counter(tokenize(c.text)) for c in self.chunks]
        self._lengths = [sum(t.values()) for t in self._terms]
        self._doc_freq = Counter(term for terms in self._terms for term in terms)
        self._avg_length = sum(self._lengths) / len(self._lengths) if self._lengths else 0.0

    @property
    def avg_length(self) -> float:
        return self._avg_length

    def idf(self, term: str) -> float:
        """Rarer terms weigh more. The +1 inside the log keeps it positive."""
        n, df = len(self.chunks), self._doc_freq.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def _term_scores(self, query_terms: set[str], i: int) -> dict[str, float]:
        """Each query term's BM25 contribution to chunk i (terms it lacks are omitted)."""
        terms, length = self._terms[i], self._lengths[i]
        if not length:  # no indexable words (only stop words or punctuation): nothing to match
            return {}
        norm = self.k1 * (1 - self.b + self.b * length / self._avg_length)
        return {
            term: self.idf(term) * terms[term] * (self.k1 + 1) / (terms[term] + norm)
            for term in query_terms
            if terms.get(term)
        }

    def score(self, query: str, i: int) -> float:
        return sum(self._term_scores(set(tokenize(query)), i).values())

    def explain(self, query: str, chunk: Chunk) -> dict[str, float]:
        """Why a chunk scored: per-term contributions, biggest first. Debug retrieval with this."""
        contributions = self._term_scores(set(tokenize(query)), self.chunks.index(chunk))
        return dict(sorted(contributions.items(), key=lambda kv: -kv[1]))

    def search(self, query: str, k: int = 4) -> list[tuple[float, Chunk]]:
        query_terms = set(tokenize(query))  # tokenize once, not once per chunk
        scored = [
            (sum(self._term_scores(query_terms, i).values()), chunk)
            for i, chunk in enumerate(self.chunks)
        ]
        hits = [(score, chunk) for score, chunk in scored if score > 0]
        hits.sort(key=lambda hit: -hit[0])
        return hits[:k]


def fence_source(chunk: Chunk) -> str:
    """One chunk in <source> tags that its own text can't close or fake.

    These very notes quote `<source id="...">`, so unescaped, a chunk could
    appear to contain a second source with an id of its own.
    """
    return fence("source", chunk.text, id=chunk.source)


def fit_budget(hits: list[tuple[float, Chunk]], max_chars: int = 6000) -> list[tuple[float, Chunk]]:
    """The hits whose fenced text fits in `max_chars`, best first.

    A hit too big for what's left is skipped, not a reason to stop: one huge
    top section shouldn't leave the model with no sources at all.
    """
    kept, used = [], 0
    for hit in hits:
        size = len(fence_source(hit[1]))
        if used + size <= max_chars:
            kept.append(hit)
            used += size
    return kept


def build_context(hits: list[tuple[float, Chunk]], max_chars: int = 6000) -> str:
    """Retrieved chunks, each fenced with its source label, within a size budget."""
    return "\n\n".join(fence_source(chunk) for _, chunk in fit_budget(hits, max_chars))


SYSTEM_PROMPT = """Answer the question using only the notes in <source> tags.
Cite each claim with the source id in square brackets, e.g. [notes/day04.md#Takeaways].
If the notes don't contain the answer, say so plainly instead of guessing."""


def answer(client: anthropic.Anthropic, index: BM25Index, question: str) -> tuple[str, list[str]]:
    """Retrieve, then answer from the retrieved notes. Returns (answer, sources used)."""
    # Only what fits the context budget reaches Claude, so only that counts as a source.
    hits = index.search(question)
    if not hits:
        return "No notes matched that question.", []
    sent = fit_budget(hits)
    if not sent:
        return "The matching notes are each too long to send; raise the context budget.", []
    context = "\n\n".join(fence_source(chunk) for _, chunk in sent)
    response = client.messages.create(
        model=DEFAULT_MODEL,
        max_tokens=DEFAULT_MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"{context}\n\nQuestion: {question}"}],
    )
    return final_answer(response), [chunk.source for _, chunk in sent]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Why did the Day 04 demo crash, and how was it caught?"
    index = BM25Index(load_notes())
    print(f"Indexed {len(index.chunks)} sections from {NOTES_DIR.name}/\n")
    for score, chunk in index.search(question):
        parts = index.explain(question, chunk).items()
        why = ", ".join(f"{term} {value:.1f}" for term, value in parts)
        print(f"  {score:5.2f}  {chunk.source}   ({why})")
    with friendly_api_errors():
        text, _ = answer(make_client(), index, question)
        print(f"\nQ: {question}\nA: {text}")
