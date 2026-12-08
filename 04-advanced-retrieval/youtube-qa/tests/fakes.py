"""Fakes for the tests: a scripted chat model and a small transcript. No Ollama, no network."""

from llama_index.core.base.llms.types import CompletionResponse, LLMMetadata
from llama_index.core.llms import CustomLLM
from llama_index.core.llms.callbacks import llm_completion_callback
from pydantic import Field
from transcript import Segment, Transcript

TOPICS = [
    "Welcome. Today we look at how the internet carries your data.",
    "A router sends packets of data between networks.",
    "DNS turns a name like example.org into an IP address.",
    "HTTPS encrypts the data between your browser and the server.",
    "Wi-Fi uses radio waves to reach the router in your home.",
    "To sum up: names, routes, and encryption make the web work.",
]


class FakeLLM(CustomLLM):
    """Answers with the first reply whose key is in the prompt, and remembers every prompt."""

    replies: dict[str, str] = Field(default_factory=dict)
    prompts: list[str] = Field(default_factory=list)

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(context_window=8192, num_output=256)

    def _reply(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return next((text for key, text in self.replies.items() if key in prompt), "OK")

    @llm_completion_callback()
    def complete(self, prompt: str, formatted: bool = False, **kwargs) -> CompletionResponse:
        return CompletionResponse(text=self._reply(prompt))

    @llm_completion_callback()
    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs):
        text = self._reply(prompt)

        def pieces():
            sent = ""
            for word in text.split(" "):
                piece = word if not sent else " " + word
                sent += piece
                yield CompletionResponse(text=sent, delta=piece)

        return pieces()


def make_transcript(youtube=True, times=True, repeat=1) -> Transcript:
    texts = TOPICS * repeat
    segments = [Segment(i * 40.0 if times else None, text) for i, text in enumerate(texts)]
    return Transcript("abcdefghijk", "How the Web Works", "English", segments, youtube=youtube)
