"""Helpers for sound and images with Ollama (Stage 5).

The `ollama` Python client already sends images to a chat model (`images=[...]` in a message),
but it does not cover speech, transcription, or image embeddings yet. Those are plain HTTP
endpoints of the Ollama server, so these helpers call them with `httpx`, which comes with the
`ollama` package:

* `speak()`: text to speech, through `/v1/audio/speech`. Returns a WAV file.
* `transcribe()`: speech to text. Takes a WAV file. Without hints it uses
  `/v1/audio/transcriptions`; with a list of names it asks the model through chat, where the
  names can go into the instructions.
* `embed_media()`: texts, images, and sounds in one vector space, through `/api/embed`.

Errors are raised like the `ollama` client raises them (`ConnectionError` and
`ollama.ResponseError`), so `OLLAMA_ERRORS` and `explain_ollama_error()` work here too.
"""

from __future__ import annotations

import base64
import io
import re
import wave
from array import array
from collections.abc import Sequence

import httpx
import ollama

from roadmap.config import get_settings
from roadmap.llm import get_client, supports_thinking

SPEECH_LIMIT = 4096  # characters per request to /v1/audio/speech


def _post(path: str, timeout: float = 600, **kwargs) -> httpx.Response:
    """POST to the Ollama server; turn HTTP errors into the `ollama` client's errors."""
    url = get_settings().ollama_host.rstrip("/") + path
    try:
        response = httpx.post(url, timeout=timeout, **kwargs)
    except httpx.ConnectError as error:
        raise ConnectionError(str(error)) from error
    if response.status_code >= 400:
        try:
            error = response.json()["error"]
            message = error["message"] if isinstance(error, dict) else error
        except (ValueError, KeyError, TypeError):
            message = response.text
        raise ollama.ResponseError(message, response.status_code)
    return response


# ---------------------------------------------------------------- WAV files


def read_wav(data: bytes) -> tuple[bytes, int, int, int]:
    """Split a WAV file into its samples and format: (pcm, rate, channels, sample width).

    A WAV file is a list of chunks, each with a 4-byte name and a 4-byte size, so the code walks
    from chunk to chunk. Recorders add chunks such as JUNK or LIST. Streamed WAV files (such as
    the ones `/v1/audio/speech` returns) have no real size for the "data" chunk: then the
    samples are everything after its header.
    """
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Not a WAV file.")
    position, fmt = 12, b""
    while position + 8 <= len(data):
        name = data[position : position + 4]
        size = int.from_bytes(data[position + 4 : position + 8], "little")
        body = position + 8
        if name == b"fmt ":
            fmt = data[body : body + 16]
        elif name == b"data":
            if len(fmt) < 16:
                raise ValueError("The WAV file has no format chunk before its samples.")
            end = body + size if 0 < size <= len(data) - body else len(data)
            channels = int.from_bytes(fmt[2:4], "little")
            rate = int.from_bytes(fmt[4:8], "little")
            width = int.from_bytes(fmt[14:16], "little") // 8
            return data[body:end], rate, channels, width
        position = body + size + size % 2  # chunks are padded to an even size
    raise ValueError("The WAV file has no data chunk.")


def write_wav(pcm: bytes, rate: int, channels: int = 1, width: int = 2) -> bytes:
    """Build a WAV file with a correct header around raw samples."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        wav.writeframes(pcm[: len(pcm) - len(pcm) % (channels * width)])
    return buffer.getvalue()


def wav_seconds(data: bytes) -> float:
    """The length of a WAV file in seconds."""
    pcm, rate, channels, width = read_wav(data)
    return len(pcm) / (rate * channels * width)


def split_wav(data: bytes, seconds: float = 60, search: float = 10) -> list[bytes]:
    """Cut a 16-bit WAV recording into pieces of at most `seconds`.

    Each cut goes into the quietest tenth of a second within the last `search` seconds of a
    piece, so a cut falls between words, not in the middle of one.
    """
    pcm, rate, channels, width = read_wav(data)
    if width != 2:
        raise ValueError("Only 16-bit WAV files can be split.")
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) - len(pcm) % (2 * channels)])
    frames, step = len(samples) // channels, int(rate * 0.1)
    pieces, start = [], 0
    while frames - start > rate * seconds:
        latest = start + int(rate * seconds) - step
        earliest = max(start + step, latest - int(rate * search))  # never before the piece
        quietest = min(
            range(earliest, max(earliest, latest) + 1, step),
            key=lambda cut: sum(v * v for v in samples[cut * channels : (cut + step) * channels]),
        )
        end = quietest + step // 2
        pieces.append(
            write_wav(samples[start * channels : end * channels].tobytes(), rate, channels)
        )
        start = end
    pieces.append(write_wav(samples[start * channels :].tobytes(), rate, channels))
    return pieces


# ---------------------------------------------------------------- speech


def split_text(text: str, limit: int = SPEECH_LIMIT) -> list[str]:
    """Cut text into pieces of at most `limit` characters, at sentence ends where possible."""
    sentences = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    pieces, current = [], ""
    for sentence in sentences:
        while len(sentence) > limit:  # a sentence longer than the limit: cut at a space
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            pieces.append(sentence[:cut])
            sentence = sentence[cut:].strip()
        if current and len(current) + 1 + len(sentence) > limit:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def speak(text: str, *, model: str | None = None, voice: str | None = None) -> bytes:
    """Turn text into speech and return it as a WAV file (16-bit mono, 24 kHz).

    Text longer than 4,096 characters is spoken in pieces, and the pieces are joined.
    """
    model = model or get_settings().speech_model
    pcm, rate, channels, width = b"", 24_000, 1, 2
    for piece in split_text(text):
        request = {"model": model, "input": piece, "response_format": "wav"}
        if voice:
            request["voice"] = voice
        samples, rate, channels, width = read_wav(_post("/v1/audio/speech", json=request).content)
        pcm += samples
    return write_wav(pcm, rate, channels, width)


TRANSCRIBE_PROMPT = "Transcribe the audio exactly as spoken. Output only the spoken words."


def transcribe(
    audio: bytes,
    *,
    model: str | None = None,
    language: str | None = "en",
    names: Sequence[str] = (),
) -> str:
    """Turn speech into text. `audio` is a WAV file as bytes.

    `names` lists people, products, or other words the model may not know. The transcription
    endpoint has no place for them, so with names the model is asked through chat instead.
    Chat cuts long audio off without an error, so the recording goes in pieces of a minute.
    """
    model = model or get_settings().audio_model
    if names:
        system = f"{TRANSCRIBE_PROMPT} These names occur in it: {', '.join(names)}."
        think = False if supports_thinking(model) else None
        texts = []
        for piece in split_wav(audio):
            response = get_client().chat(
                model=model,
                think=think,
                options={"temperature": 0},
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": "Transcribe this audio.", "images": [piece]},
                ],
            )
            texts.append((response.message.content or "").strip())
        return " ".join(text for text in texts if text)

    data = {"model": model, "response_format": "json"}
    if language:
        data["language"] = language
    files = {"file": ("audio.wav", audio, "audio/wav")}
    response = _post("/v1/audio/transcriptions", data=data, files=files)
    return response.json()["text"].strip()


# ---------------------------------------------------------------- embeddings

MediaInput = str | dict[str, str | bytes]


def _encode(item: MediaInput) -> str | dict[str, str]:
    """A text stays as it is; image and audio bytes become base64 text."""
    if isinstance(item, str):
        return item
    return {
        key: base64.b64encode(value).decode() if isinstance(value, bytes) else value
        for key, value in item.items()
    }


def embed_media(
    inputs: Sequence[MediaInput], *, model: str | None = None, batch_size: int = 16
) -> list[list[float]]:
    """Embed texts, images, and sounds into one vector space.

    Each input is a text, or a dict such as `{"image": png_bytes}`, `{"audio": wav_bytes}`,
    or `{"text": "...", "image": png_bytes}`. The vectors have length 1, so the dot product
    of two vectors is their cosine similarity.
    """
    model = model or get_settings().media_embed_model
    vectors: list[list[float]] = []
    for start in range(0, len(inputs), batch_size):
        batch = [_encode(item) for item in inputs[start : start + batch_size]]
        response = _post("/api/embed", json={"model": model, "input": batch})
        vectors.extend(response.json()["embeddings"])
    return vectors
