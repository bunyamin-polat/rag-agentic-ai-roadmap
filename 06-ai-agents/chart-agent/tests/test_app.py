"""Tests for the Gradio handlers in app.py, with a scripted model: no Ollama."""

from pathlib import Path

import app
import gradio as gr
from chart_agent import build_agent
from fakes import scripted


def test_the_sample_loads_and_is_described():
    key, text = app.load_sample()
    assert key in app.sessions
    assert text.startswith("**canteen_sales.csv**") and "1032 rows." in text


def test_a_file_that_is_not_a_table(tmp_path):
    bad = tmp_path / "notes.csv"
    bad.write_text("x\n")
    key, text = app.load(str(bad))
    assert key is None and text.startswith("⚠️ The file could not be read")
    assert app.load(None) == (None, "")


def test_a_request_without_data():
    assert app.make("A chart, please.", None) == (None, None, app.NO_DATA)
    assert app.make("   ", None) == (None, None, "")


def test_a_request_returns_the_chart_its_numbers_and_the_text():
    key, _ = app.load_sample()
    entry = app.sessions[key]
    args = {"kind": "pie", "x": "category", "y": "portions"}
    entry["agent"] = build_agent(entry["session"], model=scripted(args, "Vegan leads."))

    image, numbers, text = app.make("Share of each category?", key)

    assert Path(image).exists() and image.endswith(".png")
    assert list(numbers.columns) == ["category", "value"]
    assert numbers["category"].iloc[0] == "vegan"
    assert text == "Vegan leads."


def test_no_chart_shows_the_agent_text_and_errors_are_explained(monkeypatch):
    key, _ = app.load_sample()
    entry = app.sessions[key]
    entry["agent"] = build_agent(
        entry["session"], model=scripted(None, "The table has no prices per city.")
    )
    assert app.make("Prices per city?", key) == (None, None, "The table has no prices per city.")

    entry["agent"] = None

    def unreachable(session):
        raise ConnectionError("refused")

    monkeypatch.setattr(app, "build_agent", unreachable)
    _, _, text = app.make("A chart, please.", key)
    assert "Cannot reach Ollama" in text


def test_the_app_builds():
    assert isinstance(app.build_app(), gr.Blocks)
