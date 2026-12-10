"""A scripted chat model and fake note tools, so the agent loop runs without Ollama or MCP."""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool


class FakeToolModel(GenericFakeChatModel):
    """Replies with the scripted messages in order. Tool calls go to the real tools."""

    def bind_tools(self, tools, **kwargs):
        return self


def scripted(*replies) -> FakeToolModel:
    """Each reply is a text answer, or a (tool name, arguments) pair for one tool call."""
    messages = []
    for i, reply in enumerate(replies):
        if isinstance(reply, tuple):
            name, args = reply
            call = {"name": name, "args": args, "id": f"call-{i}"}
            messages.append(AIMessage(content="", tool_calls=[call]))
        else:
            messages.append(AIMessage(content=reply))
    return FakeToolModel(messages=iter(messages))


def note_tools(notes: dict):
    """Fake read and write tools over a dict, with the names of the real notes server."""

    @tool
    def read_note(name: str) -> str:
        """Read one note."""
        return notes.get(name, f"No note {name!r}.")

    @tool
    def write_note(name: str, text: str) -> str:
        """Write a note."""
        notes[name] = text
        return f"Saved {name}."

    return [read_note, write_note]
