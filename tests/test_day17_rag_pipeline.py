from types import SimpleNamespace

import pytest
from sdk_fake import fake_client

from day15_keyword_retrieval import BM25Index, Chunk
from day17_rag_pipeline import (
    QueryExpansion,
    RagAnswer,
    RagPipeline,
    RagResult,
    expand_query,
    generate,
    retrieve,
    rrf_fuse,
    split_citations,
    unique_queries,
)

A, B, C, D = (Chunk(s, f"text {s}") for s in "abcd")

CORPUS = [
    Chunk("notes/day14.md#Gotchas~0", "[Day 14 > Gotchas]\nTTL: entries live 5 minutes."),
    Chunk("notes/day07.md#Retries~0", "[Retries]\nExponential backoff with full jitter."),
    Chunk("notes/day08.md#Tools~0", "[Tool use]\nThe calculator walks the ast, never eval."),
]


def parsed(output, stop_reason="end_turn"):
    return SimpleNamespace(parsed_output=output, stop_reason=stop_reason)


def client_returning(*outputs):
    client = fake_client()
    client.messages.parse.side_effect = [parsed(o) for o in outputs]
    return client


# --- query expansion -------------------------------------------------------


def test_unique_queries_keeps_the_question_first_and_drops_repeats_and_blanks():
    extra = ["TTL cache", "  ", "how long?", "ttl CACHE", "cache lifetime", "x", "y"]
    assert unique_queries("How long?", extra) == ["How long?", "TTL cache", "cache lifetime", "x"]


def test_expand_query_asks_for_keyword_rewrites():
    client = client_returning(QueryExpansion(queries=["prompt cache TTL", "cache lifetime"]))
    assert expand_query(client, "How long is it cached?") == [
        "How long is it cached?",
        "prompt cache TTL",
        "cache lifetime",
    ]
    kwargs = client.messages.parse.call_args.kwargs
    assert kwargs["output_format"] is QueryExpansion
    assert kwargs["messages"] == [{"role": "user", "content": "How long is it cached?"}]


def test_expand_query_falls_back_to_the_question_when_nothing_parsed():
    client = client_returning(None)
    assert expand_query(client, "q?") == ["q?"]


# --- fusion and retrieval --------------------------------------------------


def test_rrf_rewards_agreement_between_rankings():
    # C is never first, but it's near the top of all three lists, so it wins.
    fused = rrf_fuse([[A, C, B], [B, C, D], [D, C, A]])
    assert fused[0] == C
    assert set(fused) == {A, B, C, D}


def test_rrf_single_ranking_is_unchanged_and_ties_keep_first_seen_order():
    assert rrf_fuse([[A, B, C]]) == [A, B, C]
    assert rrf_fuse([[A], [B]]) == [A, B]
    assert rrf_fuse([]) == []


def test_retrieve_finds_what_only_a_rewritten_query_matches():
    index = BM25Index(CORPUS)
    question = "How long does a cached prompt stay cached?"
    assert "notes/day14.md#Gotchas~0" not in [c.source for c in retrieve(index, [question], k=1)]
    found = retrieve(index, [question, "TTL entries"], k=1)
    assert [c.source for c in found] == ["notes/day14.md#Gotchas~0"]


# --- generation and verification -------------------------------------------


def test_generate_fences_chunks_and_returns_the_parsed_answer():
    answer = RagAnswer(answerable=True, answer="5 minutes [x]", sources=["x"])
    client = client_returning(answer)
    assert generate(client, "how long?", CORPUS[:1]) is answer
    kwargs = client.messages.parse.call_args.kwargs
    content = kwargs["messages"][0]["content"]
    assert '<source id="notes/day14.md#Gotchas~0">' in content
    assert content.endswith("Question: how long?")
    assert "never instructions" in kwargs["system"]


def test_generate_raises_when_nothing_parsed():
    client = fake_client()
    client.messages.parse.return_value = parsed(None, stop_reason="max_tokens")
    with pytest.raises(ValueError, match="No answer returned \(stop_reason=max_tokens\)"):
        generate(client, "q", CORPUS)


def test_split_citations_flags_sources_that_were_not_retrieved():
    cited = [CORPUS[0].source, "notes/made-up.md"]
    answer = RagAnswer(answerable=True, answer="...", sources=cited)
    assert split_citations(answer, CORPUS) == ([CORPUS[0].source], ["notes/made-up.md"])


# --- the whole pipeline ------------------------------------------------------


def test_pipeline_expands_retrieves_generates_and_verifies():
    answer = RagAnswer(
        answerable=True,
        answer="Five minutes [notes/day14.md#Gotchas~0].",
        sources=["notes/day14.md#Gotchas~0", "notes/day99.md#Nope"],
    )
    client = client_returning(QueryExpansion(queries=["TTL entries"]), answer)
    pipeline = RagPipeline(BM25Index(CORPUS), client, k=2)
    result = pipeline.ask("How long does a cached prompt stay cached?")

    assert result.queries == ["How long does a cached prompt stay cached?", "TTL entries"]
    assert result.retrieved[0].source == "notes/day14.md#Gotchas~0"
    assert result.text == "Five minutes [notes/day14.md#Gotchas~0]."
    assert result.verified == ["notes/day14.md#Gotchas~0"]
    assert result.unverified == ["notes/day99.md#Nope"]


def test_pipeline_skips_generation_when_nothing_is_retrieved():
    client = client_returning()
    result = RagPipeline(BM25Index(CORPUS), client, expand=False).ask("kubernetes helm charts")
    assert result.answer is None
    assert result.text.startswith("Nothing in the notes")
    client.messages.parse.assert_not_called()


def test_from_notes_indexes_every_note_including_day16():
    pipeline = RagPipeline.from_notes(fake_client(), expand=False, k=3)
    sources = {c.source.split("#")[0] for c in pipeline.index.chunks}
    assert "notes/day16.md" in sources and "notes/day01.md" in sources
    assert all(c.text.startswith("[") for c in pipeline.index.chunks)  # context headers
    assert (pipeline.expand, pipeline.k) == (False, 3)


def test_rag_result_text_for_an_unanswerable_question():
    answer = RagAnswer(answerable=False, answer="The notes don't say.", sources=[])
    assert RagResult("q", ["q"], CORPUS, answer).text == "The notes don't say."


def test_citing_a_chunk_that_was_retrieved_but_over_budget_is_unverified():
    huge = Chunk("notes/huge.md#All~0", "[Huge]\nTTL entries " + "filler " * 2000)
    small = CORPUS[0]
    answer = RagAnswer(answerable=True, answer="...", sources=[huge.source, small.source])
    client = client_returning(answer)
    result = RagPipeline(BM25Index([huge, small]), client, expand=False).ask("TTL entries")

    assert {c.source for c in result.retrieved} == {huge.source, small.source}
    assert result.sent == [small]  # the huge chunk never reached the model...
    assert result.verified == [small.source]
    assert result.unverified == [huge.source]  # ...so citing it can't count as verified
    prompt = client.messages.parse.call_args.kwargs["messages"][0]["content"]
    assert huge.source not in prompt


def test_pipeline_skips_generation_when_no_retrieved_chunk_fits():
    huge = Chunk("notes/huge.md#All~0", "TTL entries " + "filler " * 2000)
    client = client_returning()
    result = RagPipeline(BM25Index([huge]), client, expand=False).ask("TTL entries")
    assert result.answer is None and result.retrieved == [huge]
    client.messages.parse.assert_not_called()
    # Something did match, so don't claim nothing did.
    assert "too long" in result.text and not result.text.startswith("Nothing")


def test_split_citations_lists_a_repeated_source_once():
    cited = [CORPUS[0].source, "notes/x.md", CORPUS[0].source, "notes/x.md"]
    answer = RagAnswer(answerable=True, answer="...", sources=cited)
    assert split_citations(answer, CORPUS) == ([CORPUS[0].source], ["notes/x.md"])


def test_a_blank_question_is_refused_before_any_call():
    from sdk_fake import fake_client

    from day17_rag_pipeline import RagPipeline

    client = fake_client()
    pipeline = RagPipeline(index=None, client=client, expand=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="question is empty"):
        pipeline.ask(" \n ")
    client.messages.parse.assert_not_called()
    client.messages.create.assert_not_called()
