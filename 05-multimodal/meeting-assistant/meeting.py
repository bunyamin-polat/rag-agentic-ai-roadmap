"""Turn a meeting recording into a transcript, minutes, and a task list.

* **Transcript:** `gemma4:e4b` listens to the recording (Notebook 1). Names that the model cannot
  know (people, products) go into its instructions. Then the recording goes in pieces of about a
  minute, because chat with audio stops after about two and a half minutes.
* **Minutes:** `gpt-oss` reads the transcript and fills a fixed form (Notebook 1, section 8). The
  form has a summary, the decisions, the open questions, and the tasks. Each task has an owner
  and a deadline.

This module has no web UI code, so it can be tested without Gradio or Ollama (see tests/).
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from roadmap import get_chat_model
from roadmap.media import split_wav, transcribe

MAX_WORDS = 20_000  # about 26,000 tokens: fits the 32,768-token context with room for the answer
NOT_SAID = "not said"


class MeetingError(Exception):
    """A problem with the input that the user can fix, such as a file that is not a WAV file."""


# The next two classes are forms that a model fills. They have no docstrings, because
# Pydantic would send them to the model.
class Task(BaseModel):
    owner: str = Field(description="first name of the person who will do it")
    task: str = Field(description="what to do, in a few words")
    due: str = Field(description=f"the deadline exactly as said, such as 'Friday', or '{NOT_SAID}'")


class Minutes(BaseModel):
    summary: str = Field(description="two short sentences: what the meeting discussed and decided")
    decisions: list[str]
    open_questions: list[str]
    tasks: list[Task]


MINUTES_PROMPT = (
    "Write the minutes of this meeting. The summary has two short sentences: what the meeting "
    "discussed, and what it decided. An open question is not a decision. "
    "The transcript has no speaker names. Find who speaks "
    "from what is said: after a question to a person ('Anna, what about the budget?'), the next "
    "sentences are that person's answer; 'Ben here' means Ben speaks; the person who runs the "
    "meeting asks the questions. Every promise is a task: 'I will ...', 'I'll ...', 'I can ...', "
    "and also a yes to a request ('Can you take the report?' 'Yes.'), even with a condition "
    "('Yes, if ...'). When someone promises to find the answer to an open question, list that "
    "promise as a task too. Write each deadline exactly as said, without explanations, and "
    f"'{NOT_SAID}' if there is none."
    "{people}\n\nTranscript:\n{transcript}"
)


def parse_names(text: str) -> list[str]:
    """Names from a comma- or line-separated text, without empty entries or repeats."""
    names: list[str] = []
    for name in re.split(r"[,\n]", text or ""):
        name = name.strip()
        if name and name not in names:
            names.append(name)
    return names


def read_recording(path: str | Path) -> bytes:
    """Read a WAV file. Other formats raise a MeetingError with a hint."""
    data = Path(path).read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise MeetingError(
            "Please use a WAV file. Other formats (MP3, M4A) work when ffmpeg is installed."
        )
    return data


def transcribe_recording(
    wav: bytes,
    names: Sequence[str] = (),
    progress: Callable[[int, int], object] | None = None,
    transcriber: Callable[..., str] = transcribe,
) -> str:
    """Write down what was said. `progress(piece, pieces)` is called before each piece.

    Without names, the transcription endpoint takes the whole recording at once. With names,
    `transcribe()` uses chat, so we send the pieces ourselves and can report the progress.
    """
    pieces = split_wav(wav) if names else [wav]
    texts = []
    for number, piece in enumerate(pieces, 1):
        if progress:
            progress(number, len(pieces))
        texts.append(transcriber(piece, names=list(names)).strip())
    return " ".join(text for text in texts if text)


def default_model():
    """gpt-oss with a context window that holds a long meeting (Ollama's default is smaller)."""
    return get_chat_model(num_ctx=32_768, max_tokens=4096)


def write_minutes(transcript: str, names: Sequence[str] = (), model=None) -> Minutes:
    """Fill the minutes form from a transcript."""
    words = len(transcript.split())
    if words == 0:
        raise MeetingError("The transcript is empty: transcribe a recording or paste a text.")
    if words > MAX_WORDS:
        raise MeetingError(
            f"The transcript has {words:,} words. One request holds up to {MAX_WORDS:,} words "
            "(about two hours of speech): split the meeting into parts."
        )
    people = f" These people took part: {', '.join(names)}." if names else ""
    prompt = MINUTES_PROMPT.format(people=people, transcript=transcript.strip())
    model = model or default_model()
    return Minutes.model_validate(model.with_structured_output(Minutes).invoke(prompt))


def _bullets(items: Sequence[str]) -> str:
    return "\n".join(f"- {item}" for item in items) if items else "- none"


def minutes_markdown(minutes: Minutes, title: str = "Meeting", date: str = "") -> str:
    """The minutes as a Markdown document."""
    heading = f"# {title.strip() or 'Meeting'}" + (f" — {date.strip()}" if date.strip() else "")
    tasks = (
        "\n".join(f"| {task.owner} | {task.task} | {task.due} |" for task in minutes.tasks)
        or "| - | none | - |"
    )
    return (
        f"{heading}\n\n{minutes.summary}\n\n"
        f"## Decisions\n\n{_bullets(minutes.decisions)}\n\n"
        f"## Open questions\n\n{_bullets(minutes.open_questions)}\n\n"
        f"## Tasks\n\n| Who | Task | Due |\n| --- | --- | --- |\n{tasks}\n"
    )


def task_rows(minutes: Minutes) -> list[list[str]]:
    """The tasks as table rows: owner, task, due."""
    return [[task.owner, task.task, task.due] for task in minutes.tasks]


def tasks_csv(minutes: Minutes) -> str:
    """The tasks as CSV text, for a spreadsheet or a task tracker."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["owner", "task", "due"])
    writer.writerows(task_rows(minutes))
    return buffer.getvalue()
