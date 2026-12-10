"""The Gradio handlers with a fake agent: chat, approval panel, and errors."""

import app
import assistant
import pytest
from fakes import note_tools, scripted


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def notes(monkeypatch):
    """The app's session with a scripted agent and fake note tools."""
    store = {}
    model = scripted(("write_note", {"name": "lunch.txt", "text": "Friday"}), "Saved the note.")
    tools = note_tools(store)
    box = assistant.Toolbox(tools=tools, refused=[("book_room", "not approved")])
    monkeypatch.setattr(app, "_session", {"box": box, "agent": assistant.build_agent(tools, model)})
    return store


def test_the_tools_panel_marks_approval_and_refused_tools(notes):
    text = app.tools_panel(app._session["box"])
    assert "`write_note` (notes) — asks you first" in text
    assert "- ⛔ `book_room`: not approved" in text


@pytest.mark.anyio
async def test_a_write_shows_the_approval_panel_then_runs(notes):
    chat, box, panel, request = await app.respond("Write lunch.txt", [], "t1")
    assert panel["visible"] is True and box["interactive"] is False
    assert '`write_note` with {"name": "lunch.txt", "text": "Friday"}' in request
    assert notes == {}

    chat, box, panel, request = await app.approve(chat, "t1")
    assert notes == {"lunch.txt": "Friday"}
    assert panel["visible"] is False and box["interactive"] is True
    tool_box, answer = chat[-2], chat[-1]
    assert tool_box.metadata["title"].startswith("🔧 write_note")
    assert answer.content == "Saved the note."


@pytest.mark.anyio
async def test_an_empty_message_changes_nothing(notes):
    chat, *_ = await app.respond("   ", [], "t1")
    assert chat == []


@pytest.mark.anyio
async def test_ollama_errors_are_explained(notes, monkeypatch):
    async def down(*args):
        raise ConnectionError("refused")

    monkeypatch.setattr(assistant, "ask", down)
    chat, *_ = await app.respond("Hello", [], "t1")
    assert "Cannot reach Ollama" in chat[-1].content


def test_the_app_builds():
    assert app.build_app() is not None
