"""Chat about images with a local vision model (Notebook 2).

* **Image size.** A big photo costs many tokens and much time, but small text needs pixels.
  So every image is shrunk to at most 1,280 pixels on its longer side (Notebook 2).
* **One image per request.** Each question goes to the model with the newest image only. Earlier
  images stay in the chat for you, but the model gets a short note instead. Otherwise every
  image in the history would cost its tokens again on every turn.
* **Honest answers.** The system prompt asks the model to say when the image does not show
  something. It must also never guess text that it cannot read: in Notebook 2 it made up fine
  print.

This module has no web UI code, so it can be tested without Gradio or Ollama (see tests/).
"""

from __future__ import annotations

import io
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageOps

from roadmap import get_client, get_settings

MAX_SIDE = 1280
DEFAULT_QUESTION = "Describe this image."
EARLIER_IMAGE = "(An earlier image: it is no longer shown to you.)"

SYSTEM_PROMPT = (
    "You answer questions about the images the user sends. Use what you see in the newest "
    "image; the answer may also need a small step of reasoning from it. If the image does not "
    "show what the question asks, say so in one sentence. Never guess text that you cannot "
    "read clearly: say that it is too small or unclear. Numbers you estimate, such as "
    "calories or sizes, are estimates: say so. If the question is unclear, ask one short "
    "question to clarify instead of guessing. Keep answers short."
)


class ImageError(Exception):
    """A file that is not an image this app can read."""


@dataclass
class PreparedImage:
    """An image that is ready for the model, with its old and new size."""

    data: bytes  # JPEG
    width: int
    height: int
    original: tuple[int, int]


def prepare_image(path: str | Path, max_side: int = MAX_SIDE) -> PreparedImage:
    """Read an image, turn it upright (phone photos), shrink it, and encode it as JPEG."""
    try:
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except (OSError, ValueError) as error:  # PIL raises UnidentifiedImageError, an OSError
        raise ImageError(f"{Path(path).name} is not an image that can be read.") from error
    original = image.size
    image.thumbnail((max_side, max_side))  # keeps the aspect ratio, never enlarges
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=90)
    return PreparedImage(buffer.getvalue(), image.width, image.height, original)


@dataclass
class Turn:
    """One message of the chat: who wrote it, its text, and the image files it carries."""

    role: str
    text: str = ""
    images: list[str] = field(default_factory=list)


def turns_from_chat(history: Sequence[dict]) -> list[Turn]:
    """Turn Gradio chat messages into turns. Messages in a row from the user become one turn.

    Gradio gives each message's content as a string, a file dict, or a list of parts such as
    {"type": "text", "text": ...} and {"type": "file", "file": {"path": ...}}.
    """
    turns: list[Turn] = []
    for message in history:
        content = message["content"]
        parts = content if isinstance(content, list) else [content]
        texts, images = [], []
        for part in parts:
            if isinstance(part, str):
                texts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                texts.append(part.get("text", ""))
            elif isinstance(part, dict):
                file = part.get("file", part)  # {"type": "file", "file": {...}} or {"path": ...}
                if isinstance(file, dict) and file.get("path"):
                    images.append(file["path"])
        text = " ".join(t.strip() for t in texts if t.strip())
        if turns and turns[-1].role == message["role"] == "user":
            turns[-1].text = " ".join(t for t in (turns[-1].text, text) if t)
            turns[-1].images += images
        else:
            turns.append(Turn(message["role"], text, images))
    return turns


def latest_image(turns: Sequence[Turn]) -> str | None:
    """The newest image file in the chat, or None."""
    for turn in reversed(turns):
        if turn.images:
            return turn.images[-1]
    return None


def to_messages(turns: Sequence[Turn], image: bytes | None) -> list[dict]:
    """Messages for Ollama: the system prompt, the chat, and the newest image only.

    The image goes with the user turn that brought it. Earlier images become a short note.
    """
    newest = max((i for i, turn in enumerate(turns) if turn.images), default=None)
    messages: list[dict[str, object]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for index, turn in enumerate(turns):
        text = turn.text or (DEFAULT_QUESTION if turn.role == "user" else "")
        message: dict[str, object] = {"role": turn.role, "content": text}
        if index == newest and image is not None:
            message["images"] = [image]
        elif turn.images:
            message["content"] = f"{EARLIER_IMAGE} {text}"
        messages.append(message)
    return messages


@dataclass
class Stats:
    """What one answer cost: the time and the prompt tokens (the image counts as tokens too)."""

    seconds: float = 0.0
    prompt_tokens: int = 0


class ImageChat:
    """Streams answers about images from a vision model on the Ollama server."""

    def __init__(self, client=None, model: str | None = None):
        self._client = client
        self.model = model or get_settings().vision_model

    @property
    def client(self):
        """The Ollama client, created on first use."""
        if self._client is None:
            self._client = get_client()
        return self._client

    def ask(
        self, turns: Sequence[Turn], image: bytes | None, stats: Stats | None = None
    ) -> Iterator[str]:
        """Stream the answer to the last user turn. `stats` is filled in at the end."""
        start = time.perf_counter()
        stream = self.client.chat(
            model=self.model,
            messages=to_messages(turns, image),
            stream=True,
            think=False,
            options={"temperature": 0},
        )
        for chunk in stream:
            if chunk.message.content:
                yield chunk.message.content
            if chunk.done and stats is not None:
                stats.seconds = time.perf_counter() - start
                stats.prompt_tokens = chunk.prompt_eval_count or 0
