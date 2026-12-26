"""Video transcripts: fetch them from YouTube or read them from a file, then cut them into chunks.

A transcript is a list of segments, each with the second it starts and its text. YouTube and
subtitle files (.srt, .vtt) have a start time for every line; a plain .txt file may have
times ("0:42" or "[00:42]") or none at all.

This module has no web UI and no model code, so it can be tested without Gradio or Ollama.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from youtube_transcript_api import (
    CouldNotRetrieveTranscript,
    IpBlocked,
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeTranscriptApi,
)

FILE_TYPES = (".srt", ".vtt", ".txt")
_ID = r"[A-Za-z0-9_-]{11}"


class TranscriptError(ValueError):
    """The transcript cannot be loaded; the message says why, in words for the user."""


@dataclass(frozen=True)
class Segment:
    """One line of a transcript."""

    start: float | None  # seconds from the start of the video; None if the file has no times
    text: str


@dataclass(frozen=True)
class Chunk:
    """Several lines joined for the search, with the time of the first one."""

    start: float | None
    text: str


@dataclass(frozen=True)
class Transcript:
    """All lines of one video or file, with its title and language."""

    video_id: str  # the YouTube id, or "file-" and a hash of the file for uploads
    title: str
    language: str
    segments: list[Segment]
    youtube: bool = False  # True if the times can link to the video on YouTube

    @property
    def has_times(self) -> bool:
        """True if at least one line has a time."""
        return any(segment.start is not None for segment in self.segments)

    @property
    def text(self) -> str:
        """The whole transcript as one text."""
        return " ".join(segment.text for segment in self.segments)

    def link(self, seconds: float) -> str | None:
        """A YouTube link that starts the video at this second, or None for files."""
        if not self.youtube:
            return None
        return f"https://www.youtube.com/watch?v={self.video_id}&t={int(seconds)}s"


def format_time(seconds: float | None) -> str:
    """3725 -> "1:02:05", 192 -> "03:12"; "--:--" if there is no time."""
    if seconds is None:
        return "--:--"
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def parse_time(text: str) -> float:
    """Seconds from "1:02:05", "03:12", "00:03:12,500" (SRT), or "00:03:12.500" (VTT)."""
    parts = text.strip().replace(",", ".").split(":")
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + float(part)
    return seconds


# ---------------------------------------------------------------- YouTube


def video_id(url: str) -> str | None:
    """Find the 11-character video id in a YouTube link, or accept a bare id.

    Works for watch?v=..., youtu.be/..., /shorts/..., /embed/..., and /live/... links.
    """
    url = url.strip()
    if re.fullmatch(_ID, url):
        return url
    parsed = urllib.parse.urlparse(url if "://" in url else "https://" + url)
    host = parsed.netloc.lower().removeprefix("www.").removeprefix("m.")
    if host == "youtu.be":
        candidate = parsed.path.lstrip("/").split("/")[0]
    elif host in ("youtube.com", "music.youtube.com", "youtube-nocookie.com"):
        query = urllib.parse.parse_qs(parsed.query)
        if "v" in query:
            candidate = query["v"][0]
        else:
            match = re.match(r"/(?:shorts|embed|live|v)/([^/?#]+)", parsed.path)
            candidate = match.group(1) if match else ""
    else:
        return None
    return candidate if re.fullmatch(_ID, candidate) else None


def video_title(video: str, timeout: float = 5.0) -> str | None:
    """The video's title from YouTube's public oEmbed endpoint (no API key), or None."""
    url = "https://www.youtube.com/oembed?format=json&url=" + urllib.parse.quote(
        f"https://www.youtube.com/watch?v={video}"
    )
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return json.load(response).get("title")
    except (OSError, ValueError):
        return None


def pick_transcript(transcripts):
    """Prefer English captions written by people, then automatic English, then any language.

    English comes in several codes ("en", "en-US", "en-GB"), so we compare the first part.
    """
    transcripts = list(transcripts)
    english = [t for t in transcripts if t.language_code.split("-")[0] == "en"]
    for group in (english, transcripts):
        manual = [t for t in group if not t.is_generated]
        if manual or group:
            return (manual or group)[0]
    raise TranscriptError("This video has no captions.")


def fetch_youtube(url: str, api=None, title=video_title) -> Transcript:
    """Download the captions of a YouTube video.

    `api` is a `YouTubeTranscriptApi` by default, and `title` looks up the video's title; tests
    pass fakes for both, so they run without the internet.
    """
    vid = video_id(url)
    if vid is None:
        raise TranscriptError("That does not look like a YouTube link.")
    api = api or YouTubeTranscriptApi()
    try:
        chosen = pick_transcript(api.list(vid))
        fetched = chosen.fetch()
    except TranscriptsDisabled:
        raise TranscriptError("This video has no captions.") from None
    except NoTranscriptFound:
        raise TranscriptError("No captions were found for this video.") from None
    except VideoUnavailable:
        raise TranscriptError("This video is not available.") from None
    except (RequestBlocked, IpBlocked):
        raise TranscriptError(
            "YouTube blocked the request (this happens on cloud servers). Download the "
            "captions as a file and upload them instead."
        ) from None
    except CouldNotRetrieveTranscript as error:
        raise TranscriptError(
            f"YouTube did not send the captions: {type(error).__name__}."
        ) from None
    except OSError:
        raise TranscriptError("Could not reach YouTube. Check your internet connection.") from None

    segments = [
        Segment(snippet.start, clean(snippet.text))
        for snippet in fetched.snippets
        if clean(snippet.text)
    ]
    if not segments:
        raise TranscriptError("The captions of this video are empty.")
    return Transcript(
        video_id=vid,
        title=title(vid) or vid,
        language=fetched.language,
        segments=segments,
        youtube=True,
    )


# ---------------------------------------------------------------- files

_TAG = re.compile(r"<[^>]+>")  # <i>, <c.colorE5E5E5>, <00:00:01.000> in subtitles
_CUE_TIME = re.compile(r"(\d{1,2}:)?\d{1,2}:\d{2}[.,]\d{1,3}\s*-->")
_TXT_TIME = re.compile(r"^[\[(]?((?:\d{1,2}:)?\d{1,2}:\d{2})[\])]?\s*(.*)$")


def clean(text: str) -> str:
    """Remove subtitle tags and line breaks, and sounds such as [Music]."""
    text = _TAG.sub("", text)
    text = re.sub(r"\[(?:music|applause|laughter)\]", "", text, flags=re.IGNORECASE)
    return " ".join(text.split())


def new_words(previous: list[str], words: list[str]) -> list[str]:
    """The words of a cue that the previous cue did not already show.

    Automatic captions roll: each cue repeats the line before it and adds a new one
    ("so today we" -> "so today we / talk about DNS"). An overlap counts from three words, or
    when the whole cue is a repeat, so that a common word such as "the" is never dropped.
    """
    for size in range(min(len(previous), len(words)), 0, -1):
        if previous[-size:] == words[:size] and (size >= 3 or size == len(words)):
            return words[size:]
    return words


def parse_subtitles(text: str) -> list[Segment]:
    """Read .srt or .vtt subtitles: a time line ("00:01:02,500 --> ...") above each cue's text.

    A cue ends at the first blank line after its text. (YouTube starts some cues with a line
    that holds only a space, so a blank line right after the time line does not end the cue.)
    """
    segments: list[Segment] = []
    previous: list[str] = []
    start: float | None = None
    lines: list[str] = []

    def end_cue() -> None:
        nonlocal previous
        words = clean(" ".join(lines)).split()
        fresh = new_words(previous, words)
        if start is not None and fresh:
            segments.append(Segment(start, " ".join(fresh)))
        previous = words or previous

    for line in text.replace("\r\n", "\n").split("\n"):
        if _CUE_TIME.match(line.strip()):
            end_cue()
            start, lines = parse_time(line.split("-->")[0]), []
        elif start is not None:
            if line.strip():
                lines.append(line)
            elif lines:
                end_cue()
                start, lines = None, []
    end_cue()
    return segments


def parse_text(text: str) -> list[Segment]:
    """Read a plain transcript.

    Times are optional: "0:42 text", "[00:42] text", or a time on its own line above the text (as
    when you copy the transcript from a YouTube page).
    """
    segments: list[Segment] = []
    start: float | None = None
    for line in text.replace("\r\n", "\n").splitlines():
        match = _TXT_TIME.match(line.strip())
        if match:
            start = parse_time(match.group(1))
            line = match.group(2)
        words = clean(line)
        if words:
            segments.append(Segment(start, words))
            start = None
    return segments


def load_file(path: str | Path) -> Transcript:
    """Read an uploaded .srt, .vtt, or .txt transcript."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in FILE_TYPES:
        raise TranscriptError(f"Upload a {', '.join(FILE_TYPES)} file.")
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig", errors="replace")
    segments = parse_text(text) if suffix == ".txt" else parse_subtitles(text)
    if not segments:
        raise TranscriptError("No text was found in this file.")
    return Transcript(
        video_id="file-" + hashlib.sha256(raw).hexdigest()[:12],
        title=path.stem.replace("_", " "),
        language="unknown",
        segments=segments,
    )


# ---------------------------------------------------------------- chunks


def chunk_segments(segments: list[Segment], size: int = 500) -> list[Chunk]:
    """Join segments into chunks of about `size` characters.

    Each chunk keeps the start time of its first segment, and repeats the last segment of the
    chunk before it (the overlap).
    """
    chunks: list[Chunk] = []
    current: list[Segment] = []
    for segment in segments:
        current.append(segment)
        if sum(len(s.text) + 1 for s in current) >= size:
            chunks.append(_join(current))
            current = [current[-1]]
    if current and (not chunks or len(current) > 1):
        chunks.append(_join(current))
    return chunks


def _join(segments: list[Segment]) -> Chunk:
    start = next((s.start for s in segments if s.start is not None), None)
    return Chunk(start, " ".join(s.text for s in segments))


def timed_text(chunks: list[Chunk]) -> str:
    """The chunks as lines for a prompt, each starting with its time, like "[03:12] ..."."""
    return "\n".join(
        f"[{format_time(chunk.start)}] {chunk.text}" if chunk.start is not None else chunk.text
        for chunk in chunks
    )
