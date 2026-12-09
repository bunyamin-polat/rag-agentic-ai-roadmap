"""Tests for meeting.py: names, recordings, transcription in pieces, minutes, and exports."""

import csv
import io

import pytest
from fakes import FakeChatModel, sample_minutes, silence
from meeting import (
    MAX_WORDS,
    MeetingError,
    Minutes,
    minutes_markdown,
    parse_names,
    read_recording,
    task_rows,
    tasks_csv,
    transcribe_recording,
    write_minutes,
)

from roadmap.media import split_wav


def test_parse_names_splits_on_commas_and_lines_and_drops_repeats():
    assert parse_names("Mia, Jonas\nPriya, Mia , ,") == ["Mia", "Jonas", "Priya"]
    assert parse_names("") == []


def test_read_recording_accepts_wav_and_rejects_other_formats(tmp_path):
    wav = tmp_path / "meeting.wav"
    wav.write_bytes(silence(1))
    assert read_recording(wav) == silence(1)

    mp3 = tmp_path / "meeting.mp3"
    mp3.write_bytes(b"ID3\x04\x00" + b"\x00" * 100)
    with pytest.raises(MeetingError, match="WAV"):
        read_recording(mp3)


def test_without_names_the_whole_recording_goes_in_one_call():
    calls = []

    def transcriber(audio, names):
        calls.append((len(audio), names))
        return " Hello. "

    wav = silence(150)
    assert transcribe_recording(wav, transcriber=transcriber) == "Hello."
    assert calls == [(len(wav), [])]


def test_with_names_the_recording_goes_in_pieces_with_progress():
    wav = silence(150)
    pieces = split_wav(wav)
    steps, calls = [], []

    def transcriber(audio, names):
        calls.append(names)
        return f"part {len(calls)}."

    def progress(piece, pieces):
        steps.append((piece, pieces))

    text = transcribe_recording(wav, ["Mia", "LeafSync"], progress, transcriber)

    assert len(pieces) >= 3  # 150 s in pieces of at most a minute
    assert steps == [(i, len(pieces)) for i in range(1, len(pieces) + 1)]
    assert calls == [["Mia", "LeafSync"]] * len(pieces)
    assert text == " ".join(f"part {i}." for i in range(1, len(pieces) + 1))


def test_write_minutes_puts_the_transcript_and_the_people_into_the_prompt():
    model = FakeChatModel(sample_minutes())

    transcript = "Jonas, where are we? I can fix it by Wednesday."
    minutes = write_minutes(transcript, ["Mia", "Jonas"], model)

    assert minutes == sample_minutes()
    assert model.schemas == [Minutes]
    prompt = model.prompts[0]
    assert "Every promise is a task" in prompt
    assert "An open question is not a decision." in prompt
    assert "These people took part: Mia, Jonas." in prompt
    assert prompt.endswith("Transcript:\nJonas, where are we? I can fix it by Wednesday.")


def test_write_minutes_without_names_and_with_a_dict_result():
    model = FakeChatModel(sample_minutes().model_dump())  # some models return a dict

    minutes = write_minutes("We met.", model=model)

    assert minutes == sample_minutes()
    assert "took part" not in model.prompts[0]


def test_write_minutes_rejects_an_empty_or_too_long_transcript():
    model = FakeChatModel(sample_minutes())
    with pytest.raises(MeetingError, match="empty"):
        write_minutes("   ", model=model)
    with pytest.raises(MeetingError, match="words"):
        write_minutes("word " * (MAX_WORDS + 1), model=model)
    assert model.prompts == []  # the model was never asked


def test_minutes_markdown_has_all_parts():
    text = minutes_markdown(sample_minutes(), "Launch planning", "2026-03-02")

    assert text.startswith("# Launch planning — 2026-03-02\n\nThe team planned the launch.")
    assert "## Decisions\n\n- The launch stays on Monday." in text
    assert "## Open questions\n\n- Same day on Android and iPhone?" in text
    assert "| Jonas | Fix the sync bug | Wednesday |" in text


def test_minutes_markdown_with_nothing_found():
    empty = Minutes(summary="A short call.", decisions=[], open_questions=[], tasks=[])

    text = minutes_markdown(empty, "  ", "")

    assert text.startswith("# Meeting\n\nA short call.")
    assert text.count("- none") == 2
    assert "| - | none | - |" in text


def test_task_rows_and_csv():
    minutes = sample_minutes()
    assert task_rows(minutes)[0] == ["Jonas", "Fix the sync bug", "Wednesday"]

    rows = list(csv.reader(io.StringIO(tasks_csv(minutes))))
    assert rows[0] == ["owner", "task", "due"]
    assert rows[2] == ["Priya", "Write the help page, with screenshots", "not said"]  # comma kept
