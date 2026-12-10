"""A scripted chat model that can "call" tools, so the real agent loop runs without Ollama."""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage


class FakeToolModel(GenericFakeChatModel):
    """Replies with the scripted messages in order. Tool calls go to the real tools."""

    def bind_tools(self, tools, **kwargs):
        return self


def scripted(chart_args: dict | None, answer: str) -> FakeToolModel:
    """One make_chart call with these arguments (if any), then the answer."""
    messages = []
    if chart_args is not None:
        call = {"name": "make_chart", "args": chart_args, "id": "call-1"}
        messages.append(AIMessage(content="", tool_calls=[call]))
    messages.append(AIMessage(content=answer))
    return FakeToolModel(messages=iter(messages))
