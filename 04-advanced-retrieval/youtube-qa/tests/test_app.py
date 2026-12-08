"""Tests for the Gradio handlers in app.py, with fake models and a fake YouTube: no network."""

import app
import ollama
import pytest
from fakes import FakeLLM, make_transcript
from llama_index.core import MockEmbedding
from transcript import Chunk, TranscriptError
from video_chat import VideoChat

SRT = """1
00:00:01,000 --> 00:00:04,000
DNS turns a name into an IP address.

2
00:01:05,000 --> 00:01:09,000
HTTPS encrypts the data you send.
"""


def no_progress(*args, **kwargs):
    pass


@pytest.fixture
def fake(monkeypatch):
    llm = FakeLLM(
        replies={
            "Write a summary": "A talk about the web. [00:01]",
            "You answer questions": "DNS turns names into numbers [00:01].",
        }
    )
    assistant = VideoChat(llm=llm, embed_model=MockEmbedding(embed_dim=8), chunk_size=40)
    monkeypatch.setattr(app, "assistant", assistant)
    monkeypatch.setattr(app, "fetch_youtube", lambda url: make_transcript())
    return assistant


def test_load_link_returns_info_summary_with_links_and_an_empty_chat(fake):
    video_id, info, summary, chat = app.load_link("https://youtu.be/abcdefghijk", no_progress)

    assert video_id == "abcdefghijk"
    assert "### How the Web Works" in info and "[YouTube](" in info
    assert (
        summary == "A talk about the web. [00:01](https://www.youtube.com/watch?v=abcdefghijk&t=1s)"
    )
    assert chat == []


def test_load_file_reads_an_uploaded_transcript(fake, tmp_path):
    path = tmp_path / "web_basics.srt"
    path.write_text(SRT, encoding="utf-8")

    video_id, info, summary, _ = app.load_file(str(path), no_progress)

    assert video_id.startswith("file-")
    assert "### web basics" in info and "uploaded file" in info
    assert summary == "A talk about the web. [00:01]"  # no links for a file


def test_load_shows_transcript_errors(fake, monkeypatch):
    def blocked(url):
        raise TranscriptError("YouTube blocked the request.")

    monkeypatch.setattr(app, "fetch_youtube", blocked)

    video_id, info, summary, _ = app.load_link("https://youtu.be/abcdefghijk", no_progress)

    assert video_id is None
    assert info == "⚠️ YouTube blocked the request."
    assert summary == app.EMPTY_SUMMARY


def test_missing_model_says_what_to_pull(fake, monkeypatch):
    def missing_model(transcript):
        raise ollama.ResponseError("model 'nomic-embed-text' not found", 404)

    monkeypatch.setattr(fake, "add", missing_model)

    _, info, _, _ = app.load_link("https://youtu.be/abcdefghijk", no_progress)

    assert "`ollama pull nomic-embed-text`" in info


def test_summary_steps_name_the_part():
    assert app.summary_step(1, 1) == "Summarizing the transcript ..."
    assert app.summary_step(2, 4) == "Summarizing part 2 of 3 ..."
    assert app.summary_step(4, 4) == "Combining the notes ..."


def test_respond_streams_the_answer_then_the_parts_used(fake):
    video_id, *_ = app.load_link("https://youtu.be/abcdefghijk", no_progress)

    updates = list(app.respond("What does DNS do?", [], video_id))

    chat, textbox = updates[-1]
    assert textbox == ""
    assert len(updates) > 2  # the answer arrives in pieces
    assert chat[1]["content"] == (
        "DNS turns names into numbers [00:01](https://www.youtube.com/watch?v=abcdefghijk&t=1s)."
    )
    assert chat[2].metadata["title"] == app.SOURCES_TITLE
    assert "**[" in chat[2].content and "&t=" in chat[2].content


def test_respond_asks_for_a_video_first(fake):
    [(chat, _)] = list(app.respond("Hello?", [], None))

    assert chat[-1]["content"] == "Load a video first."


def test_to_llama_skips_source_boxes_and_removes_links():
    history = [
        {"role": "user", "content": [{"type": "text", "text": "What is DNS?"}]},
        {
            "role": "assistant",
            "content": "It turns names into numbers [03:12](https://x.y/?t=192s).",
        },
        {"role": "assistant", "content": "- parts", "metadata": {"title": app.SOURCES_TITLE}},
    ]

    messages = app.to_llama(history)

    assert [(m.role.value, m.content) for m in messages] == [
        ("user", "What is DNS?"),
        ("assistant", "It turns names into numbers [03:12]."),
    ]


def test_sources_show_times_and_the_first_words():
    chunks = [Chunk(192.0, "word " * 40), Chunk(None, "No time here.")]

    youtube = app.sources_markdown(chunks, make_transcript(youtube=True))
    file = app.sources_markdown(chunks, make_transcript(youtube=False))

    assert youtube.splitlines()[0].startswith("- **[03:12](https://www.youtube.com/watch?v=")
    assert youtube.splitlines()[0].endswith(" ...")
    assert youtube.splitlines()[1] == "- No time here."
    assert file.splitlines()[0].startswith("- **03:12** word")


def test_the_app_builds():
    assert app.build_app() is not None
