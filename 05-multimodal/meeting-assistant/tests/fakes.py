"""Fakes for the tests: a scripted chat model and a short recording. No Ollama, no network."""

from meeting import Minutes, Task

from roadmap.media import write_wav

RATE = 8000


def silence(seconds: float) -> bytes:
    """A WAV file of silence."""
    return write_wav(b"\x00\x00" * int(RATE * seconds), RATE)


def sample_minutes() -> Minutes:
    return Minutes(
        summary="The team planned the launch.",
        decisions=["The launch stays on Monday."],
        open_questions=["Same day on Android and iPhone?"],
        tasks=[
            Task(owner="Jonas", task="Fix the sync bug", due="Wednesday"),
            Task(owner="Priya", task="Write the help page, with screenshots", due="not said"),
        ],
    )


class FakeChatModel:
    """Stands in for a LangChain chat model with structured output, and remembers the prompts."""

    def __init__(self, result):
        self.result = result
        self.prompts: list[str] = []
        self.schemas: list[type] = []

    def with_structured_output(self, schema):
        self.schemas.append(schema)
        return self

    def invoke(self, prompt: str):
        self.prompts.append(prompt)
        return self.result
