"""Fakes for the tests: a streaming Ollama client and small images. No Ollama, no network."""

from types import SimpleNamespace

from PIL import Image


def make_image(path, size=(400, 300), color="red", exif=None):
    """Save a plain image file and return its path as a string."""
    image = Image.new("RGB", size, color)
    if exif is None:
        image.save(path)
    else:
        image.save(path, exif=exif)
    return str(path)


def chunk(text, done=False, prompt_tokens=None):
    return SimpleNamespace(
        message=SimpleNamespace(content=text), done=done, prompt_eval_count=prompt_tokens
    )


class FakeClient:
    """Streams a fixed reply word by word, like `ollama.Client.chat(stream=True)`."""

    def __init__(self, reply="A red apple.", prompt_tokens=612, error=None):
        self.reply = reply
        self.prompt_tokens = prompt_tokens
        self.error = error
        self.calls: list[dict] = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        words = self.reply.split(" ")

        def stream():
            for number, word in enumerate(words):
                yield chunk(word if number == 0 else " " + word)
            yield chunk("", done=True, prompt_tokens=self.prompt_tokens)

        return stream()
