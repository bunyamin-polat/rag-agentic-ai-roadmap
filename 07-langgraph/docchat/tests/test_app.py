"""Tests for the Gradio handlers in app.py, with fake embeddings and scripted steps: no Ollama."""

import app
import gradio as gr
import pytest
from docchat import NO_ANSWER, Verdict
from fakes import FakeSteps, fake_embed


@pytest.fixture
def fake(monkeypatch):
    steps = FakeSteps()
    monkeypatch.setattr(app, "default_embed", fake_embed)
    monkeypatch.setattr(app, "steps", steps.as_dict)
    app.graphs.clear()
    return steps


def test_the_samples_load(fake):
    key, status = app.load_samples()
    assert key in app.graphs
    assert status.startswith("2 documents,") and "handbook.md, it_faq.html" in status


def test_no_documents_and_empty_questions():
    assert app.load(None) == (None, "")
    chat, box = app.respond("How many vacation days?", [], None)
    assert chat[-1]["content"] == app.NO_DOCUMENTS and box == ""
    assert app.respond("  ", [], None) == ([], "")


def test_an_answer_comes_with_sources_and_a_verification(fake):
    key, _ = app.load_samples()

    chat, _ = app.respond("How many vacation days?", [], key)

    assert chat[1] == {"role": "assistant", "content": "Answer 1 [1]"}
    assert chat[2].metadata["title"] == app.SOURCES_TITLE and "**[1]**" in chat[2].content
    assert chat[3].metadata["title"] == app.CHECK_TITLE
    assert chat[3].content.startswith("Every statement is supported")


def test_an_unverified_answer_lists_the_problems(fake):
    fake.verdicts = [Verdict(supported=False, problems=["The 30 days are not in the sources."])]
    key, _ = app.load_samples()

    chat, _ = app.respond("How many vacation days?", [], key)

    assert "The 30 days are not in the sources." in chat[-1].content


def test_a_question_out_of_scope_has_no_boxes(fake):
    fake.relevant = False
    key, _ = app.load_samples()
    chat, _ = app.respond("What is the capital of France?", [], key)
    assert chat[-1] == {"role": "assistant", "content": NO_ANSWER}
    assert len(chat) == 2


def test_ollama_errors_are_explained(monkeypatch):
    def unreachable(texts):
        raise ConnectionError("refused")

    monkeypatch.setattr(app, "default_embed", unreachable)
    app.graphs.clear()
    key, status = app.load_samples()
    assert key is None and "Cannot reach Ollama" in status


def test_the_app_builds():
    assert isinstance(app.build_app(), gr.Blocks)
