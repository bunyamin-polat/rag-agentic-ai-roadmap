"""Tests for the Gradio handler in app.py, with a scripted model: no Ollama."""

import app
import gradio as gr
import pytest
from fakes import scripted
from sql_agent import build_agent


@pytest.fixture
def agent_with(monkeypatch):
    def use(*steps):
        agent = build_agent(app.database, model=scripted(*steps))
        monkeypatch.setattr(app, "_agent", agent)
        return agent

    return use


def test_an_empty_question_changes_nothing():
    assert app.respond("   ", []) == ([], "")


def test_an_answer_comes_with_a_closed_sql_box(agent_with):
    agent_with("SELECT lead FROM teams WHERE name = 'Support'", "= Tom leads Support.")

    chat, box = app.respond("Who leads Support?", [])

    assert box == ""
    assert chat[0] == {"role": "user", "content": "Who leads Support?"}
    assert chat[1] == {"role": "assistant", "content": "Tom leads Support."}
    sql = chat[2]
    assert sql.metadata == {"title": app.SQL_TITLE, "status": "done"}
    assert sql.content == "```sql\nSELECT lead FROM teams WHERE name = 'Support';\n```"


def test_an_answer_without_queries_has_no_sql_box(agent_with):
    agent_with("= I can only read the database.")
    chat, _ = app.respond("Delete the Finance team.", [])
    assert chat[-1] == {"role": "assistant", "content": "I can only read the database."}


def test_the_history_for_the_agent_leaves_out_the_sql_boxes():
    history = [
        {"role": "user", "content": [{"type": "text", "text": "Who leads Support?"}]},
        {"role": "assistant", "content": "Tom."},
        {"role": "assistant", "content": "```sql ...```", "metadata": {"title": app.SQL_TITLE}},
    ]
    assert app.chat_history(history) == [
        {"role": "user", "content": "Who leads Support?"},
        {"role": "assistant", "content": "Tom."},
    ]


def test_ollama_errors_are_explained(monkeypatch):
    def unreachable():
        raise ConnectionError("refused")

    monkeypatch.setattr(app, "get_agent", unreachable)
    chat, _ = app.respond("Who leads Support?", [])
    assert "Cannot reach Ollama" in chat[-1]["content"]


def test_the_page_lists_the_tables_and_builds():
    assert "- **teams**: 5 rows" in app.tables_overview()
    assert isinstance(app.build_app(), gr.Blocks)
