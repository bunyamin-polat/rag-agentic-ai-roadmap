"""Offline tests for `roadmap.media`: the HTTP calls go to a fake, no Ollama server needed."""

import base64
import json
from array import array
from types import SimpleNamespace

import httpx
import ollama
import pytest

from roadmap import explain_ollama_error, media


def streamed_wav(pcm: bytes, rate: int = 24_000) -> bytes:
    """A WAV file like /v1/audio/speech sends: its header says the length is unknown (max)."""
    wav = media.write_wav(pcm, rate)
    return wav[:4] + b"\xff\xff\xff\xff" + wav[8:40] + b"\xff\xff\xff\xff" + wav[44:]


class FakeServer:
    """Answers `httpx.post` calls with prepared responses and records each request."""

    def __init__(self, *responses: httpx.Response):
        self.responses = list(responses)
        self.requests: list[dict] = []

    def post(self, url, **kwargs):
        self.requests.append({"url": url, **kwargs})
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


@pytest.fixture
def server(monkeypatch):
    def install(*responses):
        fake = FakeServer(*responses)
        monkeypatch.setattr(media.httpx, "post", fake.post)
        return fake

    return install


def test_streamed_wav_gets_a_correct_header():
    pcm = b"\x01\x00" * 24_000  # one second of 16-bit mono samples

    samples, rate, channels, width = media.read_wav(streamed_wav(pcm))
    fixed = media.write_wav(samples, rate, channels, width)

    assert (samples, rate, channels, width) == (pcm, 24_000, 1, 2)
    assert media.wav_seconds(fixed) == 1.0
    assert int.from_bytes(fixed[40:44], "little") == len(pcm)  # the real length


def chunk(name: bytes, body: bytes) -> bytes:
    return name + len(body).to_bytes(4, "little") + body + b"\x00" * (len(body) % 2)


def test_read_wav_walks_the_chunks():
    """Recorders add chunks such as JUNK or LIST, and a LIST can contain the word "data"."""
    pcm = b"\x02\x00" * 800
    fmt = media.write_wav(b"", 16_000)[20:36]  # the 16 bytes of a mono 16-bit fmt chunk
    body = (
        b"WAVE"
        + chunk(b"JUNK", b"\x00" * 28)
        + chunk(b"fmt ", fmt)
        + chunk(b"LIST", b"INFOICMT" + b"no data here")
        + chunk(b"data", pcm)
        + chunk(b"LIST", b"INFOISFT" + b"a recorder")
    )
    wav = b"RIFF" + len(body).to_bytes(4, "little") + body

    assert media.read_wav(wav) == (pcm, 16_000, 1, 2)


def test_read_wav_refuses_other_files():
    with pytest.raises(ValueError, match="Not a WAV"):
        media.read_wav(b"ID3\x03 an mp3 file")


def test_split_text_keeps_sentences_under_the_limit():
    text = "One two three. " * 10 + "x" * 30

    pieces = media.split_text(text, limit=40)

    assert all(len(piece) <= 40 for piece in pieces)
    assert " ".join(pieces).replace(" ", "") == text.replace(" ", "")
    assert pieces[0] == "One two three. One two three."


def test_speak_joins_the_pieces_of_a_long_text(server, monkeypatch):
    monkeypatch.setattr(media, "split_text", lambda text: ["First part.", "Second part."])
    fake = server(httpx.Response(200, content=streamed_wav(b"\x00\x00" * 12_000)))

    wav = media.speak("First part. Second part.", model="phonon:en", voice="default")

    assert media.wav_seconds(wav) == 1.0  # two half-second pieces
    assert [r["json"]["input"] for r in fake.requests] == ["First part.", "Second part."]
    assert fake.requests[0]["url"].endswith("/v1/audio/speech")
    assert fake.requests[0]["json"]["voice"] == "default"


def test_transcribe_sends_the_wav_as_a_file(server):
    fake = server(httpx.Response(200, json={"text": "  Hello from Brightleaf.\n"}))

    text = media.transcribe(b"RIFF....WAVE", model="gemma4:e4b")

    assert text == "Hello from Brightleaf."
    request = fake.requests[0]
    assert request["url"].endswith("/v1/audio/transcriptions")
    assert request["data"] == {"model": "gemma4:e4b", "response_format": "json", "language": "en"}
    assert request["files"]["file"][1] == b"RIFF....WAVE"


def test_embed_media_sends_images_as_base64_in_batches(server):
    fake = server(httpx.Response(200, json={"embeddings": [[1.0, 0.0], [0.0, 1.0]]}))

    vectors = media.embed_media(["a red dress", {"image": b"\x89PNG"}], batch_size=1)

    assert vectors == [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]  # one reply per batch
    sent = [r["json"]["input"] for r in fake.requests]
    assert sent == [["a red dress"], [{"image": base64.b64encode(b"\x89PNG").decode()}]]


@pytest.mark.parametrize(
    "body",
    [
        {"error": {"message": 'model "phonon:en" not found, try pulling it first'}},  # /v1/...
        {"error": "model 'phonon:en' not found"},  # /api/...
    ],
)
def test_missing_model_says_what_to_pull(server, body):
    server(httpx.Response(404, content=json.dumps(body).encode()))

    with pytest.raises(ollama.ResponseError) as error:
        media.speak("Hello.")

    assert "`ollama pull phonon:en`" in explain_ollama_error(error.value)


def test_no_server_is_a_connection_error(monkeypatch):
    def refuse(url, **kwargs):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(media.httpx, "post", refuse)

    with pytest.raises(ConnectionError):
        media.transcribe(b"RIFF")


def tone_with_gaps(seconds: float, gaps: list[float], rate: int = 1000) -> bytes:
    """A loud 16-bit WAV with a short silence (0.2 s) at each time in `gaps`."""
    samples = array("h", [8000 if (i // 5) % 2 else -8000 for i in range(int(seconds * rate))])
    for gap in gaps:
        for i in range(int(gap * rate), int((gap + 0.2) * rate)):
            samples[i] = 0
    return media.write_wav(samples.tobytes(), rate)


def test_split_wav_cuts_in_the_silence():
    wav = tone_with_gaps(150, gaps=[55.0, 112.0])

    pieces = media.split_wav(wav, seconds=60, search=10)

    lengths = [media.wav_seconds(piece) for piece in pieces]
    first_cut, second_cut = lengths[0], lengths[0] + lengths[1]
    assert len(pieces) == 3
    assert 55.0 <= first_cut <= 55.2  # inside the first silence
    assert 112.0 <= second_cut <= 112.2  # inside the second silence
    assert sum(lengths) == pytest.approx(150)


def test_split_wav_with_short_pieces_still_moves_on():
    """A search window longer than a piece must not cut before the start of the piece."""
    pieces = media.split_wav(tone_with_gaps(30, gaps=[]), seconds=5, search=10)

    lengths = [media.wav_seconds(piece) for piece in pieces]
    assert all(0 < length <= 5 for length in lengths)
    assert sum(lengths) == pytest.approx(30)


def test_a_short_recording_is_not_split():
    assert len(media.split_wav(tone_with_gaps(30, gaps=[]), seconds=60)) == 1


def test_transcribe_with_names_asks_through_chat_in_pieces(monkeypatch):
    calls = []

    class FakeClient:
        def chat(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(message=SimpleNamespace(content=f" part {len(calls)} "))

    monkeypatch.setattr(media, "get_client", lambda: FakeClient())
    monkeypatch.setattr(media, "supports_thinking", lambda model: True)
    wav = tone_with_gaps(130, gaps=[55.0, 112.0])

    text = media.transcribe(wav, model="gemma4:e4b", names=["LeafSync", "Priya"])

    assert text == "part 1 part 2 part 3"
    system = calls[0]["messages"][0]["content"]
    assert system.endswith("These names occur in it: LeafSync, Priya.")
    assert calls[0]["think"] is False
    assert all(call["messages"][1]["images"][0][:4] == b"RIFF" for call in calls)
