"""Tests for the Gradio handlers in app.py, with fake models: no Ollama, no network."""

from pathlib import Path

import app
import gradio as gr
import ollama
import pytest
from fakes import sample_minutes, silence
from meeting import MeetingError


def no_progress(*args, **kwargs):
    pass


def test_transcribe_asks_for_a_recording_first():
    transcript, status = app.run_transcribe(None, "", no_progress)
    assert transcript == ""
    assert "Upload or record" in status


def test_transcribe_rejects_a_file_that_is_not_wav(tmp_path):
    path = tmp_path / "meeting.mp3"
    path.write_bytes(b"ID3" + b"\x00" * 50)

    transcript, status = app.run_transcribe(str(path), "", no_progress)

    assert transcript == ""
    assert "WAV" in status


def test_transcribe_returns_the_text_and_counts(tmp_path, monkeypatch):
    path = tmp_path / "meeting.wav"
    path.write_bytes(silence(30))
    seen = {}

    def fake_transcribe(wav, names, progress):
        seen["names"] = names
        progress(1, 1)
        return "Okay, let's start. Jonas, where are we?"

    monkeypatch.setattr(app, "transcribe_recording", fake_transcribe)

    transcript, status = app.run_transcribe(str(path), "Mia, Jonas", no_progress)

    assert transcript == "Okay, let's start. Jonas, where are we?"
    assert seen["names"] == ["Mia", "Jonas"]
    assert "30 s of speech, 7 words" in status


def test_transcribe_explains_a_missing_model(tmp_path, monkeypatch):
    path = tmp_path / "meeting.wav"
    path.write_bytes(silence(5))

    def missing(*args, **kwargs):
        raise ollama.ResponseError("model 'gemma4:e4b' not found", 404)

    monkeypatch.setattr(app, "transcribe_recording", missing)

    transcript, status = app.run_transcribe(str(path), "", no_progress)

    assert transcript == ""
    assert "ollama pull gemma4:e4b" in status


def test_minutes_returns_markdown_rows_and_two_files(monkeypatch):
    seen = {}

    def fake_write(transcript, names):
        seen.update(transcript=transcript, names=names)
        return sample_minutes()

    monkeypatch.setattr(app, "write_minutes", fake_write)

    text, files, status = app.run_minutes(
        "We met.", "Mia", "Launch planning", "2026-03-02", no_progress
    )

    assert seen == {"transcript": "We met.", "names": ["Mia"]}
    assert text.startswith("# Launch planning — 2026-03-02")
    assert "| Jonas | Fix the sync bug | Wednesday |" in text
    assert [Path(f).name for f in files] == ["minutes.md", "tasks.csv"]
    assert Path(files[0]).read_text(encoding="utf-8") == text
    assert Path(files[1]).read_text(encoding="utf-8").startswith("owner,task,due")
    assert status == "2 tasks, 1 decision."


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (MeetingError("The transcript is empty."), "⚠️ The transcript is empty."),
        (ConnectionError("refused"), "Cannot reach Ollama"),
    ],
)
def test_minutes_show_errors_instead_of_failing(monkeypatch, error, message):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(app, "write_minutes", fail)

    text, files, status = app.run_minutes("We met.", "", "", "", no_progress)

    assert (text, files) == (app.EMPTY_MINUTES, None)
    assert message in status


def test_minutes_with_an_empty_transcript_never_call_the_model():
    _, _, status = app.run_minutes("", "", "", "", no_progress)
    assert "empty" in status


def test_sample_meeting_is_spoken_once_and_then_reused(tmp_path, monkeypatch):
    calls = []

    def fake_speak(text):
        calls.append(text)
        return silence(75)

    monkeypatch.setattr(app, "speak", fake_speak)
    monkeypatch.setattr(app, "CACHE", tmp_path / ".cache")

    first = app.load_sample(no_progress)
    second = app.load_sample(no_progress)

    assert first == second
    path, names, title, status = first
    assert Path(path).read_bytes() == silence(75)
    assert "Priya" in names and title == app.SAMPLE_TITLE
    assert "75 s of speech" in status
    assert len(calls) == 1 and "Brightleaf Go" in calls[0]


def test_the_app_builds():
    assert isinstance(app.build_app(), gr.Blocks)
