"""Meeting assistant: a recording becomes a transcript, minutes, and a task list.

Run it from the repo root:

    uv run python 05-multimodal/meeting-assistant/app.py
"""

from __future__ import annotations

import datetime as dt
import os
import tempfile
from pathlib import Path

import gradio as gr
from meeting import (
    MeetingError,
    minutes_markdown,
    parse_names,
    read_recording,
    tasks_csv,
    transcribe_recording,
    write_minutes,
)

from roadmap import OLLAMA_ERRORS, explain_ollama_error
from roadmap.media import speak, wav_seconds

HERE = Path(__file__).parent
CACHE = HERE / ".cache"
SAMPLE_TEXT = HERE.parent / "data" / "brightleaf_meeting.txt"
SAMPLE_NAMES = "Brightleaf, Brightleaf Go, LeafSync, Mia, Jonas, Priya, Tom"
SAMPLE_TITLE = "Brightleaf Go launch planning"
EMPTY_MINUTES = "*The minutes appear here.*"


def count(items, word: str) -> str:
    """'1 task', '2 tasks'."""
    return f"{len(items)} {word}{'' if len(items) == 1 else 's'}"


# Gradio shows a progress bar for a handler whose argument defaults to gr.Progress().
def load_sample(progress=gr.Progress()):  # noqa: B008
    """Let phonon read the made-up sample meeting aloud once, and keep the recording.

    Returns the recording, the names, the title, and a status line.
    """
    path = CACHE / "brightleaf_meeting.wav"
    if not path.exists():
        progress(0.1, desc="phonon reads the sample meeting aloud ...")
        try:
            wav = speak(SAMPLE_TEXT.read_text(encoding="utf-8"))
        except OLLAMA_ERRORS as error:
            return None, SAMPLE_NAMES, SAMPLE_TITLE, explain_ollama_error(error)
        CACHE.mkdir(exist_ok=True)
        path.write_bytes(wav)
    seconds = wav_seconds(path.read_bytes())
    status = f"Sample meeting loaded: {seconds:.0f} s of speech. Now press **1. Transcribe**."
    return str(path), SAMPLE_NAMES, SAMPLE_TITLE, status


def run_transcribe(audio_path: str | None, names_text: str, progress=gr.Progress()):  # noqa: B008
    """Write down what was said. Returns the transcript and a status line."""
    if not audio_path:
        return "", "⚠️ Upload or record a meeting first, or use the sample meeting."
    try:
        wav = read_recording(audio_path)
        progress(0.0, desc="Listening ...")
        transcript = transcribe_recording(
            wav,
            parse_names(names_text),
            progress=lambda piece, pieces: progress(
                piece / (pieces + 1), desc=f"Listening to part {piece} of {pieces} ..."
            ),
        )
    except MeetingError as error:
        return "", f"⚠️ {error}"
    except OLLAMA_ERRORS as error:
        return "", explain_ollama_error(error)
    status = (
        f"{wav_seconds(wav):.0f} s of speech, {len(transcript.split())} words. Check the names in "
        "the transcript, then press **2. Write the minutes**."
    )
    return transcript, status


def run_minutes(transcript: str, names_text: str, title: str, date: str, progress=gr.Progress()):  # noqa: B008
    """Write the minutes. Returns the minutes, two files to download, and a status line."""
    try:
        progress(0.3, desc="Writing the minutes ...")
        minutes = write_minutes(transcript or "", parse_names(names_text))
    except MeetingError as error:
        return EMPTY_MINUTES, None, f"⚠️ {error}"
    except OLLAMA_ERRORS as error:
        return EMPTY_MINUTES, None, explain_ollama_error(error)

    text = minutes_markdown(minutes, title, date)
    folder = Path(tempfile.mkdtemp(prefix="minutes-"))
    (folder / "minutes.md").write_text(text, encoding="utf-8")
    (folder / "tasks.csv").write_text(tasks_csv(minutes), encoding="utf-8")
    files = [str(folder / "minutes.md"), str(folder / "tasks.csv")]
    status = f"{count(minutes.tasks, 'task')}, {count(minutes.decisions, 'decision')}."
    return text, files, status


def build_app() -> gr.Blocks:
    """Build the Gradio page and connect its events to the functions above."""
    with gr.Blocks(title="Meeting assistant") as app:
        gr.Markdown(
            "# Meeting assistant\n"
            "Upload or record a meeting. The assistant writes down what was said, and then the "
            "minutes: the decisions, the open questions, and who does what by when."
        )
        with gr.Row():
            with gr.Column(scale=1):
                audio = gr.Audio(
                    label="Recording (WAV)",
                    sources=["upload", "microphone"],
                    type="filepath",
                    format="wav",
                )
                sample = gr.Button("Use the sample meeting", size="sm")
                names = gr.Textbox(
                    label="Names in the meeting",
                    placeholder="People, products, and other names, separated by commas",
                )
                transcribe_button = gr.Button("1. Transcribe", variant="primary")
                transcript = gr.Textbox(
                    label="Transcript: check the names, or paste a transcript",
                    lines=10,
                    max_lines=20,
                )
                with gr.Row():
                    title = gr.Textbox(label="Title", value="Meeting")
                    date = gr.Textbox(label="Date", value=lambda: dt.date.today().isoformat())
                minutes_button = gr.Button("2. Write the minutes", variant="primary")
                status = gr.Markdown()
            with gr.Column(scale=1):
                minutes = gr.Markdown(EMPTY_MINUTES)
                files = gr.File(label="Download", file_count="multiple")

        sample.click(load_sample, outputs=[audio, names, title, status])
        transcribe_button.click(run_transcribe, inputs=[audio, names], outputs=[transcript, status])
        minutes_button.click(
            run_minutes,
            inputs=[transcript, names, title, date],
            outputs=[minutes, files, status],
        )
    return app


if __name__ == "__main__":
    build_app().launch(server_name="127.0.0.1", server_port=int(os.getenv("PORT", "7865")))
