"""Shared settings, read from environment variables and the repo-level `.env` file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]

# Load `.env` once on import. Existing environment variables win over the file.
load_dotenv(REPO_ROOT / ".env")

DEFAULT_CHAT_MODEL = "gpt-oss:20b"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"

# Stage 5: models for images and sound.
DEFAULT_VISION_MODEL = "gemma4:e4b"  # reads images
DEFAULT_AUDIO_MODEL = "gemma4:e4b"  # listens: speech to text
DEFAULT_SPEECH_MODEL = "phonon:en"  # speaks: text to speech
# draws: text to image. A Hugging Face model for `diffusers`, not an Ollama model (Notebook 3).
DEFAULT_IMAGE_MODEL = "black-forest-labs/FLUX.2-klein-4B"
DEFAULT_MEDIA_EMBED_MODEL = "embeddinggemma-2:740m"  # texts, images, and sounds as vectors


@dataclass(frozen=True)
class Settings:
    """Runtime configuration for talking to a local Ollama server."""

    chat_model: str
    embed_model: str
    ollama_host: str
    vision_model: str = DEFAULT_VISION_MODEL
    audio_model: str = DEFAULT_AUDIO_MODEL
    speech_model: str = DEFAULT_SPEECH_MODEL
    image_model: str = DEFAULT_IMAGE_MODEL
    media_embed_model: str = DEFAULT_MEDIA_EMBED_MODEL


def get_settings() -> Settings:
    """Build settings from the current environment."""
    return Settings(
        chat_model=os.getenv("CHAT_MODEL", DEFAULT_CHAT_MODEL),
        embed_model=os.getenv("EMBED_MODEL", DEFAULT_EMBED_MODEL),
        ollama_host=os.getenv("OLLAMA_HOST", DEFAULT_OLLAMA_HOST),
        vision_model=os.getenv("VISION_MODEL", DEFAULT_VISION_MODEL),
        audio_model=os.getenv("AUDIO_MODEL", DEFAULT_AUDIO_MODEL),
        speech_model=os.getenv("SPEECH_MODEL", DEFAULT_SPEECH_MODEL),
        image_model=os.getenv("IMAGE_MODEL", DEFAULT_IMAGE_MODEL),
        media_embed_model=os.getenv("MEDIA_EMBED_MODEL", DEFAULT_MEDIA_EMBED_MODEL),
    )
