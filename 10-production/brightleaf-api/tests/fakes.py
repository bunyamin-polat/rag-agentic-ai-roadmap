"""A scripted model and a fixed search, so the service runs without Ollama."""

from assistant import Assistant
from cache import AnswerCache
from langchain_core.documents import Document
from langchain_core.messages import AIMessageChunk
from traces import TraceFile

VACATION = Document(
    page_content="## 3. Vacation\n\nFull-time employees get 28 vacation days per calendar year.",
    metadata={"source": "handbook.md"},
)


class FakeModel:
    """Streams scripted replies in order. A reply is a text, or an error to raise."""

    def __init__(self, *replies):
        """Keep the replies and count the calls."""
        self.replies, self.calls = list(replies), 0

    def stream(self, messages):
        """Yield the next reply word by word."""
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        for word in reply.split(" "):
            yield AIMessageChunk(content=word + " ")
        usage = {"input_tokens": 100, "output_tokens": 7, "total_tokens": 107}
        yield AIMessageChunk(content="", usage_metadata=usage)


class BreaksInTheMiddle:
    """Sends one word and then loses the connection."""

    calls = 0

    def stream(self, messages):
        """One word, then an error."""
        self.calls += 1
        yield AIMessageChunk(content="You ")
        raise ConnectionError("gone")


def make_assistant(
    tmp_path, model, gate=lambda text: True, supported=lambda question, answer, context: False
) -> Assistant:
    """An assistant with the fake parts and its own trace file."""
    return Assistant(
        search=lambda question: [VACATION],
        model=model,
        gate=gate,
        supported=supported,
        cache=AnswerCache("test"),
        traces=TraceFile(tmp_path / "traces.jsonl"),
        pause=lambda seconds: None,
    )
