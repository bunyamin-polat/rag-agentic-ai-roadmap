"""A scripted chat model that can "call" tools, so the real agent loop runs without Ollama."""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage


class FakeToolModel(GenericFakeChatModel):
    """Replies with the scripted messages in order. Tool calls go to the real tools."""

    def bind_tools(self, tools, **kwargs):
        return self


def scripted(*steps) -> FakeToolModel:
    """Each step is a SQL string (a run_query call) or the final answer text (after "=")."""
    messages = []
    for number, step in enumerate(steps):
        if step.startswith("="):
            messages.append(AIMessage(content=step[1:].strip()))
        else:
            call = {"name": "run_query", "args": {"sql": step}, "id": f"call-{number}"}
            messages.append(AIMessage(content="", tool_calls=[call]))
    return FakeToolModel(messages=iter(messages))
