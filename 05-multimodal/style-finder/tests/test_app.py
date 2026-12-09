"""Tests for the Gradio handler in app.py, with a fake catalog and fake models: no Ollama."""

import app
import gradio as gr
import ollama
import pytest
from fakes import FakeClient, FakeEmbed, make_catalog
from finder import ANY, StyleFinder
from PIL import Image


def no_progress(*args, **kwargs):
    pass


@pytest.fixture
def client(monkeypatch, tmp_path):
    fake = FakeClient(reply="The Knitted scarf ($29) matches.")
    finder = StyleFinder(make_catalog(tmp_path / "catalog"), embed=FakeEmbed(), client=fake)
    monkeypatch.setattr(app, "finder", finder)
    return fake


def run(*args):
    return list(app.search(*args, no_progress))


def test_nothing_to_search_for(client):
    assert run(None, "  ", ANY, 250) == [([], app.NO_INPUT)]
    assert client.calls == []


def test_words_find_products_and_stream_a_recommendation(client):
    updates = run(None, "a scarf", ANY, 250)

    items, first = updates[0]
    assert first == "*Writing a recommendation ...*"
    assert len(items) == 4
    assert all(caption.count(" · $") == 1 for _, caption in items)
    assert updates[-1] == (items, "The Knitted scarf ($29) matches.")
    assert len(updates) > 3  # the answer streams


def test_a_photo_is_read_and_sent_with_the_matches(client, tmp_path):
    Image.new("RGB", (2000, 1000), "red").save(tmp_path / "dress.png")

    updates = run(str(tmp_path / "dress.png"), "", "accessory", 250)

    items, _ = updates[-1]
    assert [caption for _, caption in items] == ["Knitted scarf · $29"]
    message = client.calls[0]["messages"][1]
    assert message["images"][0][:2] == b"\xff\xd8"  # the photo, as JPEG
    assert "category 'accessory'" in message["content"]


def test_filters_that_leave_nothing(client):
    assert run(None, "shoes", "shoes", 50) == [([], app.NO_MATCH)]
    assert client.calls == []


def test_a_photo_that_cannot_be_read(client, tmp_path):
    (tmp_path / "notes.png").write_text("not an image")
    items, answer = run(str(tmp_path / "notes.png"), "", ANY, 250)[-1]
    assert items == [] and "could not be read" in answer


def test_a_missing_model_is_explained(monkeypatch, tmp_path):
    error = ollama.ResponseError("model 'gemma4:e4b' not found", 404)
    finder = StyleFinder(
        make_catalog(tmp_path / "catalog"), embed=FakeEmbed(), client=FakeClient(error=error)
    )
    monkeypatch.setattr(app, "finder", finder)

    items, answer = run(None, "a scarf", ANY, 250)[-1]

    assert items == [] and "ollama pull gemma4:e4b" in answer


def test_the_app_builds():
    assert isinstance(app.build_app(), gr.Blocks)
