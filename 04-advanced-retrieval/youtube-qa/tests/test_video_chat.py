"""Tests for video_chat.py with a scripted fake model and mock embeddings: no Ollama needed."""

import re

import pytest
from fakes import TOPICS, FakeLLM, make_transcript
from llama_index.core import MockEmbedding
from llama_index.core.llms import ChatMessage
from transcript import Chunk
from video_chat import NO_ANSWER, VideoChat, split_parts, with_links


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM(
        replies={
            "Rewrite the user's latest question": '{"question": "What does DNS do?"}',
            "Write notes on this part": "- [00:00] A note.",
            "Write a summary": "The video explains the web. [00:40]",
            "You answer questions": "DNS turns names into addresses [01:20].",
        }
    )


@pytest.fixture
def chat(llm) -> VideoChat:
    # Tiny chunks, so every sentence is its own chunk and the search has something to choose.
    return VideoChat(llm=llm, embed_model=MockEmbedding(embed_dim=8), chunk_size=40, top_k=2)


def test_a_video_is_indexed_once(chat):
    transcript = make_transcript()

    video = chat.add(transcript)

    assert chat.add(transcript) is video
    assert len(video.chunks) == len(TOPICS)


def test_split_parts_keeps_order_and_size():
    chunks = [Chunk(float(i), "x" * 30) for i in range(5)]

    parts = split_parts(chunks, max_chars=70)

    assert [len(part) for part in parts] == [2, 2, 1]
    assert [c.start for part in parts for c in part] == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_a_short_video_is_summarized_in_one_call(chat, llm):
    video = chat.add(make_transcript())
    steps = []

    summary = chat.summarize(video, progress=lambda step, total: steps.append((step, total)))

    assert summary == "The video explains the web. [00:40]"
    assert steps == [(1, 1)]
    assert len(llm.prompts) == 1
    assert "[01:20] DNS turns a name" in llm.prompts[0]  # every chunk comes with its time
    assert "Take every time from the text above" in llm.prompts[0]


def test_a_long_video_is_summarized_part_by_part(llm):
    chat = VideoChat(llm=llm, embed_model=MockEmbedding(embed_dim=8), chunk_size=40, part_chars=150)
    video = chat.add(make_transcript(repeat=2))
    steps = []

    chat.summarize(video, progress=lambda step, total: steps.append((step, total)))

    notes = [p for p in llm.prompts if "Write notes on this part" in p]
    assert len(notes) == len(steps) - 1 >= 2
    assert steps[-1] == (len(steps), len(steps))
    assert "Notes on part 1:\n- [00:00] A note." in llm.prompts[-1]  # the combine step


def test_the_summary_is_kept(chat, llm):
    video = chat.add(make_transcript())
    chat.summarize(video)

    chat.summarize(video)

    assert len(llm.prompts) == 1


def test_no_times_are_asked_for_when_the_file_has_none(chat, llm):
    chat.summarize(chat.add(make_transcript(youtube=False, times=False)))

    assert "[" not in llm.prompts[0].split("Write a summary")[0].split("\n\n", 1)[1]
    assert "like [03:12]" not in llm.prompts[0]


def test_hybrid_search_finds_the_chunk_with_the_words_in_time_order(chat):
    video = chat.add(make_transcript())

    chunks = chat.retrieve(video, "What does DNS do with a name?")

    assert any("DNS turns a name" in chunk.text for chunk in chunks)
    assert [c.start for c in chunks] == sorted(c.start for c in chunks)


def test_a_follow_up_is_rewritten_and_the_previous_question_searched_too(chat, llm):
    video = chat.add(make_transcript())
    history = [
        ChatMessage(role="user", content="How does HTTPS protect data?"),
        ChatMessage(role="assistant", content="It encrypts it [02:00]."),
    ]

    chunks = chat.retrieve(video, "And what does it do?", history)

    assert any("Rewrite the user's latest question" in p for p in llm.prompts)
    texts = " ".join(chunk.text for chunk in chunks)
    assert "DNS turns a name" in texts  # from the rewritten question
    assert "HTTPS encrypts" in texts  # from the previous question


def test_ask_streams_an_answer_grounded_in_summary_and_parts(chat, llm):
    video = chat.add(make_transcript())
    video.summary = "A short video about the web."

    chunks, stream = chat.ask(video, "What does DNS do?")
    answer = "".join(stream)

    assert answer == "DNS turns names into addresses [01:20]."
    system = llm.prompts[-1]
    parts = system.split("Transcript parts:\n")[1]
    assert "A short video about the web." in system
    assert "DNS turns a name" in parts
    assert all(re.match(r"\[\d{2}:\d{2}\] ", line) for line in parts.splitlines()[: len(chunks)])
    assert NO_ANSWER in system
    assert chunks


def test_times_become_links_only_for_youtube_videos():
    text = "See [03:12] and [1:02:05]; [00:10](already a link) stays."

    linked = with_links(text, make_transcript(youtube=True))

    assert "[03:12](https://www.youtube.com/watch?v=abcdefghijk&t=192s)" in linked
    assert "[1:02:05](https://www.youtube.com/watch?v=abcdefghijk&t=3725s)" in linked
    assert "[00:10](already a link)" in linked
    assert with_links(text, make_transcript(youtube=False)) == text


def test_hybrid_search_fuses_more_candidates_than_it_keeps(llm):
    chat = VideoChat(
        llm=llm, embed_model=MockEmbedding(embed_dim=8), chunk_size=40, top_k=2, candidates=5
    )

    retriever = chat.add(make_transcript()).retriever
    vector, bm25 = retriever._retrievers

    assert vector._similarity_top_k == 5  # each list hands over 5 candidates
    assert bm25.similarity_top_k == 5
    assert retriever.similarity_top_k == 2  # the fused list keeps the best 2
