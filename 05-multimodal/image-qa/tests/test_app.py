"""Tests for the Gradio handler in app.py, with a fake Ollama client: no network."""

import app
import gradio as gr
import ollama
import pytest
from fakes import FakeClient, make_image
from image_chat import ImageChat


@pytest.fixture
def client(monkeypatch):
    fake = FakeClient(reply="A red apple.", prompt_tokens=612)
    monkeypatch.setattr(app, "assistant", ImageChat(client=fake, model="fake-vision"))
    return fake


def last(updates):
    """The last update of a streaming handler: (chat, input box, status)."""
    *_, final = updates
    return final


def test_an_empty_message_changes_nothing(client):
    chat, box, status = last(app.respond({"text": "  ", "files": []}, []))
    assert chat == [] and box == app.EMPTY_BOX and status == ""
    assert client.calls == []


def test_a_question_without_an_image_asks_for_one(client):
    chat, _, _ = last(app.respond({"text": "What is this?", "files": []}, []))
    assert chat[-1] == {"role": "assistant", "content": app.NO_IMAGE}
    assert client.calls == []


def test_an_image_and_a_question_stream_an_answer_with_a_status_line(client, tmp_path):
    path = make_image(tmp_path / "apple.png")

    updates = list(app.respond({"text": "What is this?", "files": [path]}, []))

    assert len(updates) > 2  # the answer streams
    chat, box, status = updates[-1]
    assert chat == [
        {"role": "user", "content": {"path": path}},
        {"role": "user", "content": "What is this?"},
        {"role": "assistant", "content": "A red apple."},
    ]
    assert box == app.EMPTY_BOX
    assert status == "fake-vision · 0.0 s · 612 prompt tokens · image 400 x 300"


def test_a_follow_up_uses_the_image_from_the_chat(client, tmp_path):
    path = make_image(tmp_path / "apple.png")
    history = [  # as Gradio sends the chat back
        {"role": "user", "content": [{"type": "file", "file": {"path": path}}]},
        {"role": "user", "content": [{"type": "text", "text": "What is this?"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "A red apple."}]},
    ]

    last(app.respond({"text": "What color is it?", "files": []}, history))

    messages = client.calls[0]["messages"]
    assert "images" in messages[1]  # the earlier question, which brought the image
    assert messages[-1] == {"role": "user", "content": "What color is it?"}


def test_the_status_line_tells_when_an_image_was_shrunk(client, tmp_path):
    path = make_image(tmp_path / "big.png", size=(2560, 1920))
    _, _, status = last(app.respond({"text": "", "files": [path]}, []))
    assert status.endswith("image 1280 x 960, shrunk from 2560 x 1920")


def test_a_file_that_is_not_an_image_gets_a_message(client, tmp_path):
    path = tmp_path / "notes.png"
    path.write_text("not an image")

    chat, _, _ = last(app.respond({"text": "What is this?", "files": [str(path)]}, []))

    assert chat[-1]["content"].startswith("⚠️ notes.png is not an image")
    assert client.calls == []


def test_a_missing_model_is_explained(monkeypatch, tmp_path):
    error = ollama.ResponseError("model 'gemma4:e4b' not found", 404)
    monkeypatch.setattr(app, "assistant", ImageChat(client=FakeClient(error=error), model="x"))

    chat, _, _ = last(app.respond({"text": "Hi", "files": [make_image(tmp_path / "a.png")]}, []))

    assert "ollama pull gemma4:e4b" in chat[-1]["content"]


def test_hints_and_errors_of_the_app_are_not_sent_to_the_model():
    history = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": app.NO_IMAGE},
        {"role": "assistant", "content": "⚠️ notes.png is not an image that can be read."},
    ]
    assert [turn.role for turn in app.chat_turns(history)] == ["user"]


def test_the_app_builds():
    assert isinstance(app.build_app(), gr.Blocks)
