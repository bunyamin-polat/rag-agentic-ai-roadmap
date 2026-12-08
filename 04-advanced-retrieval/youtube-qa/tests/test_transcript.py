"""Tests for transcript.py: links, subtitle files, chunks, and YouTube with a fake API (offline)."""

from types import SimpleNamespace

import pytest
from transcript import (
    Segment,
    TranscriptError,
    chunk_segments,
    fetch_youtube,
    format_time,
    load_file,
    parse_subtitles,
    parse_text,
    parse_time,
    pick_transcript,
    timed_text,
    video_id,
)
from youtube_transcript_api import (
    FetchedTranscript,
    FetchedTranscriptSnippet,
    IpBlocked,
    TranscriptsDisabled,
)

ID = "dQw4w9WgXcQ"


@pytest.mark.parametrize(
    "url",
    [
        f"https://www.youtube.com/watch?v={ID}",
        f"https://youtube.com/watch?v={ID}&t=42s&list=PL123",
        f"https://m.youtube.com/watch?feature=share&v={ID}",
        f"https://youtu.be/{ID}?si=abc",
        f"https://www.youtube.com/shorts/{ID}",
        f"https://www.youtube.com/embed/{ID}",
        f"https://www.youtube.com/live/{ID}?feature=share",
        f"youtube.com/watch?v={ID}",
        ID,
    ],
)
def test_video_id_from_every_link_form(url):
    assert video_id(url) == ID


@pytest.mark.parametrize(
    "url",
    ["https://vimeo.com/12345", "https://www.youtube.com/watch?v=short", "hello", ""],
)
def test_video_id_rejects_other_links(url):
    assert video_id(url) is None


def test_times_are_formatted_and_parsed():
    assert format_time(192) == "03:12"
    assert format_time(3725) == "1:02:05"
    assert format_time(None) == "--:--"
    assert parse_time("03:12") == 192
    assert parse_time("1:02:05") == 3725
    assert parse_time("00:03:12,500") == 192.5
    assert parse_time("00:03:12.500") == 192.5


SRT = """1
00:00:01,000 --> 00:00:03,500
Welcome to the <i>talk</i>.

2
00:00:03,500 --> 00:00:06,000
[Music]

3
00:00:06,000 --> 00:00:09,000
Today we look at DNS
and how it works.
"""

VTT_AUTO = """WEBVTT
Kind: captions
Language: en

00:00:00.500 --> 00:00:02.000 align:start position:0%
so<00:00:00.800><c> today</c><00:00:01.000><c> we</c><00:00:01.200><c> talk</c>

00:00:02.000 --> 00:00:02.010 align:start position:0%
so today we talk

00:00:02.010 --> 00:00:04.000 align:start position:0%
so today we talk
about<00:00:02.500><c> the</c><00:00:03.000><c> internet</c>

00:00:04.000 --> 00:00:06.000 align:start position:0%
about the internet
the network of networks
"""


def test_srt_cues_keep_their_start_times_without_tags_or_sounds():
    segments = parse_subtitles(SRT)

    assert segments == [
        Segment(1.0, "Welcome to the talk."),
        Segment(6.0, "Today we look at DNS and how it works."),
    ]


def test_rolling_automatic_captions_are_not_repeated():
    segments = parse_subtitles(VTT_AUTO)

    assert [s.text for s in segments] == [
        "so today we talk",
        "about the internet",
        "the network of networks",
    ]
    assert [s.start for s in segments] == [0.5, 2.01, 4.0]


# The real format of a caption file downloaded from YouTube: some cues start with a line that
# holds only a space, and every cue repeats the line before it.
VTT_YOUTUBE = (
    "WEBVTT\nKind: captions\nLanguage: en\n\n"
    "00:00:00.240 --> 00:00:02.470 align:start position:0%\n \n"
    "Welcome.<00:00:00.960><c> Today</c><00:00:01.439><c> we're</c><00:00:01.680><c> diving</c>\n\n"
    "00:00:02.470 --> 00:00:02.480 align:start position:0%\nWelcome. Today we're diving\n \n\n"
    "00:00:02.480 --> 00:00:04.870 align:start position:0%\nWelcome. Today we're diving\n"
    "into<00:00:03.040><c> the</c><00:00:03.520><c> internet.</c>\n\n"
    "00:00:04.870 --> 00:00:04.880 align:start position:0%\ninto the internet.\n \n\n"
    "00:00:04.880 --> 00:00:06.630 align:start position:0%\ninto the internet.\n"
    "From<00:00:05.040><c> the</c><00:00:05.440><c> Wi-Fi</c><00:00:05.839><c> signals</c>\n"
)


def test_youtube_caption_files_keep_the_right_start_times():
    segments = parse_subtitles(VTT_YOUTUBE)

    assert segments == [
        Segment(0.24, "Welcome. Today we're diving"),
        Segment(2.48, "into the internet."),
        Segment(4.88, "From the Wi-Fi signals"),
    ]


def test_plain_text_with_times_in_both_styles():
    text = "0:00\nWelcome to the talk.\n0:42\nWhat is DNS?\n[01:30] DNS turns names into numbers.\n"

    assert parse_text(text) == [
        Segment(0.0, "Welcome to the talk."),
        Segment(42.0, "What is DNS?"),
        Segment(90.0, "DNS turns names into numbers."),
    ]


def test_plain_text_without_times():
    segments = parse_text("First paragraph.\n\nSecond paragraph.\n")

    assert segments == [Segment(None, "First paragraph."), Segment(None, "Second paragraph.")]


def test_load_file_reads_subtitles_and_names_the_transcript(tmp_path):
    path = tmp_path / "dns_basics.srt"
    path.write_text(SRT, encoding="utf-8")

    transcript = load_file(path)

    assert transcript.title == "dns basics"
    assert transcript.video_id.startswith("file-")
    assert transcript.has_times
    assert transcript.link(60) is None  # a file has no video to link to
    assert load_file(path).video_id == transcript.video_id  # same bytes, same id


def test_load_file_refuses_other_types_and_empty_files(tmp_path):
    other = tmp_path / "talk.mp3"
    other.write_bytes(b"\x00")
    empty = tmp_path / "empty.vtt"
    empty.write_text("WEBVTT\n", encoding="utf-8")

    with pytest.raises(TranscriptError, match="Upload"):
        load_file(other)
    with pytest.raises(TranscriptError, match="No text"):
        load_file(empty)


def test_chunks_keep_the_first_start_time_and_overlap_by_one_segment():
    segments = [Segment(float(i * 10), f"Sentence number {i} is here.") for i in range(10)]

    chunks = chunk_segments(segments, size=80)

    assert [chunk.start for chunk in chunks] == [0.0, 20.0, 40.0, 60.0, 80.0]
    assert chunks[0].text.endswith("Sentence number 2 is here.")
    assert chunks[1].text.startswith("Sentence number 2 is here.")  # the overlap
    assert chunks[-1].text.endswith("Sentence number 9 is here.")


def test_a_short_transcript_is_one_chunk():
    chunks = chunk_segments([Segment(0.0, "Hi."), Segment(2.0, "Bye.")], size=500)

    assert len(chunks) == 1
    assert chunks[0].text == "Hi. Bye."


def test_timed_text_starts_every_line_with_its_time():
    chunks = chunk_segments([Segment(192.0, "DNS turns names into numbers.")])

    assert timed_text(chunks) == "[03:12] DNS turns names into numbers."


# ---------------------------------------------------------------- YouTube, with a fake API


def caption(code: str, generated: bool, texts=("Hello.",)):
    snippets = [
        FetchedTranscriptSnippet(text=t, start=i * 2.0, duration=2.0) for i, t in enumerate(texts)
    ]
    fetched = FetchedTranscript(
        snippets=snippets, video_id=ID, language=code, language_code=code, is_generated=generated
    )
    return SimpleNamespace(language_code=code, is_generated=generated, fetch=lambda: fetched)


class FakeApi:
    def __init__(self, captions=(), error=None):
        self.captions, self.error = list(captions), error

    def list(self, vid):
        if self.error:
            raise self.error
        return self.captions


def test_pick_prefers_human_english_then_automatic_english_then_any_language():
    auto_en, human_us, human_de = caption("en", True), caption("en-US", False), caption("de", False)

    assert pick_transcript([auto_en, human_de, human_us]) is human_us
    assert pick_transcript([human_de, auto_en]) is auto_en
    assert pick_transcript([human_de]) is human_de
    with pytest.raises(TranscriptError, match="no captions"):
        pick_transcript([])


def test_fetch_youtube_builds_a_transcript_with_links():
    api = FakeApi([caption("en", True, texts=("Hello and welcome.", "[Music]", "Let's begin."))])

    transcript = fetch_youtube(f"https://youtu.be/{ID}", api=api, title=lambda vid: "A Talk")

    assert transcript.title == "A Talk"
    assert [s.text for s in transcript.segments] == ["Hello and welcome.", "Let's begin."]
    assert transcript.link(192.4) == f"https://www.youtube.com/watch?v={ID}&t=192s"


@pytest.mark.parametrize(
    ("error", "message"),
    [(TranscriptsDisabled(ID), "no captions"), (IpBlocked(ID), "blocked"), (OSError(), "reach")],
)
def test_fetch_youtube_explains_errors(error, message):
    with pytest.raises(TranscriptError, match=message):
        fetch_youtube(ID, api=FakeApi(error=error), title=lambda vid: None)


def test_fetch_youtube_refuses_a_link_that_is_not_youtube():
    with pytest.raises(TranscriptError, match="YouTube link"):
        fetch_youtube("https://vimeo.com/1", api=FakeApi())
