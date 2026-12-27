"""Day 16 — Chunking strategies, measured instead of guessed.

Day 15 split notes at their `##` headings and moved on. But how you cut documents
decides what retrieval can find: a chunk too big buries the answer among other
words, a chunk too small loses the context that made it findable, and a cut in
the wrong place splits one fact across two chunks.

This script implements four common strategies as pure functions:

1. **Fixed-size words** with overlap: simple and predictable, blind to structure.
2. **Sentence packing**: whole sentences, packed up to a size limit.
3. **Recursive splitting**: try the biggest natural boundary first (section,
   paragraph, line, sentence, word) and only cut finer where a piece is too big.
4. **Headings + context header**: Day 15's sections, oversized ones split
   recursively, each chunk prefixed with "file > heading" so it still says what
   it's about after being cut out of its document.

Then it **measures** them: a small set of question → expected-phrase pairs over
this repo's own notes, BM25 from Day 15, and hit rate @3 (did a top-3 chunk
contain the whole phrase?). Finally it shows *contextual retrieval*: Claude
writes a one-line situating blurb for a chunk, with the full document cached
(Day 14) so blurbing many chunks of one document stays cheap.

Usage:
    python day16_chunking.py
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import anthropic

from common import DEFAULT_MODEL, fence, final_answer, friendly_api_errors, make_client
from day15_keyword_retrieval import NOTES_DIR, BM25Index, Chunk, split_sections

MAX_CHARS = 600  # size budget shared by every strategy, so the comparison is fair

Strategy = Callable[[str, str], list[Chunk]]  # (file name, markdown) -> chunks


def fixed_size(name: str, text: str, size: int = 90, overlap: int = 15) -> list[Chunk]:
    """Windows of `size` words, each starting `size - overlap` words after the last.

    The overlap means a fact cut at one window's edge appears whole in the next.
    Counting words (not characters) at least never cuts a word in half.
    """
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("need size >= 1 and 0 <= overlap < size")
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        window = words[start : start + size]
        chunks.append(Chunk(f"notes/{name}@w{start}", " ".join(window)))
        if start + size >= len(words):
            break
    return chunks


def split_sentences(text: str) -> list[str]:
    """Sentences and paragraph-level pieces. Markdown bullets and headings end at newlines."""
    pieces = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [piece.strip() for piece in pieces if piece.strip()]


def pack(pieces: Sequence[str], max_chars: int, joiner: str = " ") -> list[str]:
    """Greedily join pieces in order while the result fits; a lone oversized piece stays whole."""
    packed: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}{joiner}{piece}" if current else piece
        if current and len(candidate) > max_chars:
            packed.append(current)
            current = piece
        else:
            current = candidate
    if current:
        packed.append(current)
    return packed


def by_sentences(name: str, text: str, max_chars: int = MAX_CHARS) -> list[Chunk]:
    """Whole sentences packed up to `max_chars`. Never cuts mid-sentence."""
    return [
        Chunk(f"notes/{name}@s{i}", part)
        for i, part in enumerate(pack(split_sentences(text), max_chars))
    ]


SEPARATORS = ("\n## ", "\n\n", "\n", ". ", " ")


def recursive_split(text: str, max_chars: int, separators: Sequence[str] = SEPARATORS) -> list[str]:
    """Split on the coarsest separator present, recursing into pieces that are still too big.

    Pieces are re-packed so small neighbours share a chunk instead of each
    becoming a tiny fragment. Visible separators stay with the piece they belong
    to ("## " starts the next section, "." ends the sentence), so the output
    holds every word of the input, in order.
    """
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    for i, sep in enumerate(separators):
        if sep not in text:
            continue
        pieces = text.split(sep)
        if sep == "\n## ":
            pieces = pieces[:1] + ["## " + p for p in pieces[1:]]
        elif sep == ". ":
            pieces = [p + "." for p in pieces[:-1]] + pieces[-1:]
        joiner = sep if sep.isspace() else ("\n" if sep.startswith("\n") else " ")
        out: list[str] = []
        for part in pack([p.strip() for p in pieces if p.strip()], max_chars, joiner):
            out.extend(recursive_split(part, max_chars, separators[i + 1 :]))
        return out
    return [text[k : k + max_chars] for k in range(0, len(text), max_chars)]  # one huge "word"


def by_recursive(name: str, text: str, max_chars: int = MAX_CHARS) -> list[Chunk]:
    return [
        Chunk(f"notes/{name}@r{i}", part) for i, part in enumerate(recursive_split(text, max_chars))
    ]


def document_title(markdown: str, fallback: str) -> str:
    match = re.search(r"(?m)^# (.+)$", markdown)
    return match.group(1).strip() if match else fallback


def by_headings_with_context(name: str, text: str, max_chars: int = MAX_CHARS) -> list[Chunk]:
    """Day 15's sections, oversized ones split further, each prefixed with where it came from.

    A bullet like "- Each hit refreshes the timer." means little alone; with
    "Day 14 — Prompt caching > Gotchas" in front of it, BM25 can match "caching"
    and Claude knows which timer.
    """
    title = document_title(text, name)
    chunks = []
    for section in split_sections(name, text):
        heading = section.source.split("#", 1)[1]
        header = title if heading == title else f"{title} > {heading}"
        for i, part in enumerate(recursive_split(section.text, max_chars)):
            chunks.append(Chunk(f"{section.source}~{i}", f"[{header}]\n{part}"))
    return chunks


STRATEGIES: dict[str, Strategy] = {
    "fixed-size words": fixed_size,
    "sentence packing": by_sentences,
    "recursive": by_recursive,
    "headings + context": by_headings_with_context,
}


def chunk_corpus(strategy: Strategy, documents: dict[str, str]) -> list[Chunk]:
    return [chunk for name, text in sorted(documents.items()) for chunk in strategy(name, text)]


# This day's own write-up quotes the eval questions word for word, so its chunks
# would outrank the real answers: the test set leaking into the corpus.
EVAL_EXCLUDES = frozenset({"day16.md"})


def load_documents(
    notes_dir: Path = NOTES_DIR, exclude: frozenset[str] = EVAL_EXCLUDES
) -> dict[str, str]:
    return {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(notes_dir.glob("*.md"))
        if path.name not in exclude
    }


@dataclass(frozen=True)
class EvalCase:
    question: str
    expected: str  # a phrase that a useful chunk must contain whole


# Questions phrased the way a reader would ask, not copied from the notes.
EVAL_SET = (
    EvalCase("Why can't I set temperature any more?", "requests that set them are rejected"),
    EvalCase("How should a retry pick its wait time?", "full jitter"),
    EvalCase("Is the calculator tool safe from code injection?", "walks the `ast`"),
    EvalCase("How are injected instructions in web pages handled?", "untrusted_page"),
    EvalCase("How long does a cached prompt stay cached?", "5 minutes from the start"),
)


def contains(chunk: Chunk, phrase: str) -> bool:
    """Whitespace- and case-insensitive: a phrase wrapped across lines still counts."""
    squash = lambda s: " ".join(s.lower().split())  # noqa: E731
    return squash(phrase) in squash(chunk.text)


def hit_rate(chunks: list[Chunk], cases: Sequence[EvalCase], k: int = 3) -> float:
    """Share of questions where a top-k BM25 result contains the expected phrase."""
    if not cases:
        raise ValueError("need at least one eval case")
    index = BM25Index(chunks)
    hits = sum(
        any(contains(chunk, case.expected) for _, chunk in index.search(case.question, k))
        for case in cases
    )
    return hits / len(cases)


@dataclass(frozen=True)
class StrategyReport:
    name: str
    count: int
    mean_chars: float
    max_chars: int
    hit_rate: float


def compare(
    documents: dict[str, str],
    cases: Sequence[EvalCase] = EVAL_SET,
    strategies: dict[str, Strategy] = STRATEGIES,
    k: int = 3,
) -> list[StrategyReport]:
    reports = []
    for name, strategy in strategies.items():
        chunks = chunk_corpus(strategy, documents)
        sizes = [len(c.text) for c in chunks] or [0]
        reports.append(
            StrategyReport(
                name, len(chunks), sum(sizes) / len(sizes), max(sizes), hit_rate(chunks, cases, k)
            )
        )
    return reports


CONTEXT_PROMPT = """Here is a chunk from the document above:
{chunk}
In one short sentence, say what this chunk is about and where it sits in the document,
so it can be found by search on its own. Reply with only that sentence."""


def contextualize(client: anthropic.Anthropic, document: str, chunk: Chunk) -> str:
    """Contextual retrieval: a one-line blurb that situates `chunk` within `document`.

    The document is the cached prefix (Day 14), so blurbing every chunk of one
    document pays full price for it once and cache-read price after that.
    Long notes clear the 512-token caching minimum; short ones are just not cached.
    """
    response = client.messages.create(
        model=DEFAULT_MODEL,
        # Thinking counts against max_tokens too; 200 could leave no room for the reply.
        max_tokens=1000,
        output_config={"effort": "low"},  # a one-liner needs no deep thinking
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        # Notes quote tags like </chunk>; fence() keeps them from closing ours.
                        "text": fence("document", document),
                        "cache_control": {"type": "ephemeral"},
                    },
                    {
                        "type": "text",
                        "text": CONTEXT_PROMPT.format(chunk=fence("chunk", chunk.text)),
                    },
                ],
            }
        ],
    )
    return final_answer(response).strip()


if __name__ == "__main__":
    documents = load_documents()
    print(f"{len(documents)} notes, {len(EVAL_SET)} eval questions, BM25 top-3\n")
    print(f"{'strategy':<20} {'chunks':>6} {'mean':>6} {'max':>6} {'hit@3':>6}")
    for r in compare(documents):
        print(f"{r.name:<20} {r.count:>6} {r.mean_chars:>6.0f} {r.max_chars:>6} {r.hit_rate:>6.0%}")

    name = "day14.md"
    chunk = by_headings_with_context(name, documents[name])[-1]
    print(f"\nContextual blurb for {chunk.source}:")
    with friendly_api_errors():
        print(f"  {contextualize(make_client(), documents[name], chunk)}")
