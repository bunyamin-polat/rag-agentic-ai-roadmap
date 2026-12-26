"""Tests for docchat.py: chunks, BM25, hybrid search, and every path through the graph."""

from pathlib import Path

import pytest
from docchat import (
    BM25,
    MAX_ATTEMPTS,
    NO_ANSWER,
    Chunk,
    Index,
    Verdict,
    ask,
    build_graph,
    load_chunks,
    numbered,
)
from fakes import FakeSteps, fake_embed

DATA = Path(__file__).parents[3] / "02-rag-fundamentals" / "data"


@pytest.fixture(scope="module")
def chunks():
    return load_chunks([DATA / "handbook.md", DATA / "it_faq.html"])


@pytest.fixture(scope="module")
def index(chunks):
    return Index(chunks, fake_embed)


def test_chunks_know_their_file(chunks):
    sources = {c.source for c in chunks}
    assert sources == {"handbook.md", "it_faq.html"}
    assert all(len(c.text) <= 800 for c in chunks)


def test_pdf_chunks_name_the_page_a_reader_sees():
    """The PDF loader counts pages from 1, like a PDF viewer. The source must say the same."""
    sources = dict.fromkeys(c.source for c in load_chunks([DATA / "handbook.pdf"]))
    assert list(sources) == [f"handbook.pdf, page {page}" for page in (1, 2, 3)]


def test_bm25_ranks_the_chunk_with_the_rare_word_first():
    bm25 = BM25(["the help desk number is 4400", "vacation days and more days", "lunch menu"])
    scores = bm25.scores("help desk")
    assert scores.argmax() == 0
    assert scores[2] == 0


def test_hybrid_search_finds_the_right_section(index):
    top = index.search("Whom do I call when my password is locked?", k=2)
    assert any("4400" in c.text for c in top)
    assert len(index.search("vacation days", k=3)) == 3


def test_chunks_without_a_matching_word_get_no_keyword_rank():
    """With no word in common, BM25 scores every chunk 0: the vector ranking alone decides."""
    chunks = [Chunk(f"text number {i}", "notes.md") for i in range(12)]

    def one_hot(texts):  # each chunk its own direction; the query points at the last chunk
        return [
            [1.0 if j == (11 if t == "zebra" else i) else 0.0 for j in range(12)]
            for i, t in enumerate(texts)
        ]

    assert Index(chunks, one_hot).search("zebra", k=1) == [chunks[11]]


def test_an_empty_index_is_refused():
    with pytest.raises(ValueError, match="no chunks"):
        Index([], fake_embed)


def test_numbered_excerpts_carry_their_source():
    text = numbered([Chunk("A", "a.md"), Chunk("B", "b.pdf, page 2")])
    assert text == "[1] (a.md)\nA\n\n[2] (b.pdf, page 2)\nB"


def test_a_relevant_question_is_answered_and_verified(index):
    fake = FakeSteps()
    state = ask(build_graph(index, fake.as_dict()), "How many vacation days?")

    assert state["answer"] == "Answer 1 [1]"
    assert state["attempts"] == 1 and state["verdict"].supported
    assert [c[0] for c in fake.calls] == ["check", "research", "verify"]


def test_a_question_the_documents_do_not_cover_is_never_researched(index):
    fake = FakeSteps(relevant=False)
    state = ask(build_graph(index, fake.as_dict()), "What is the capital of France?")

    assert state["answer"] == NO_ANSWER
    assert [c[0] for c in fake.calls] == ["check"]


def test_problems_go_back_to_research_once(index):
    fake = FakeSteps(
        verdicts=[
            Verdict(supported=False, problems=["The number 30 is not in the sources."]),
            Verdict(supported=True, problems=[]),
        ]
    )
    state = ask(build_graph(index, fake.as_dict()), "How many vacation days?")

    assert state["answer"] == "Answer 2 [1]" and state["attempts"] == 2
    research_calls = [c for c in fake.calls if c[0] == "research"]
    assert research_calls == [
        ("research", ()),
        ("research", ("The number 30 is not in the sources.",)),
    ]


def test_the_round_limit_stops_an_answer_that_never_passes(index):
    bad = Verdict(supported=False, problems=["Unsupported."])
    fake = FakeSteps(verdicts=[bad])
    state = ask(build_graph(index, fake.as_dict()), "How many vacation days?")

    assert state["attempts"] == MAX_ATTEMPTS
    assert not state["verdict"].supported
