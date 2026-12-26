"""The Brightleaf assistant: an agent with the tools of two MCP servers, safe by construction.

- Pinned tools: a tool is used only if its name, description, and arguments match the
  fingerprint in `approved_tools.json`. A new or changed tool is refused.
- Approval: the agent pauses before every tool that changes a note, and a person decides.

Review the tools, then approve them (this writes `approved_tools.json`):

    uv run python 09-mcp/brightleaf-mcp/assistant.py --review
    uv run python 09-mcp/brightleaf-mcp/assistant.py --approve
"""

import asyncio
import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.messages import AIMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from roadmap import get_chat_model

HERE = Path(__file__).parent
APPROVED_FILE = HERE / "approved_tools.json"
NOTES_DIR = HERE / "notes"
NEEDS_APPROVAL = ("write_note", "delete_note")  # every tool that changes something

SYSTEM_PROMPT = (
    "You are the assistant of Brightleaf, a made-up software company. Today is {today}. "
    "Use the tools for every fact about Brightleaf's rules, its canteen, and the user's notes, "
    "and take every number from the tools, never from memory. If the tools do not cover a "
    "question, say that you cannot find it in Brightleaf's data. Write or delete a note only "
    "when the user asks for it."
)


def connections(notes_dir: Path = NOTES_DIR) -> dict:
    """The two servers, both started as subprocesses over stdio."""
    return {
        "brightleaf": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(HERE / "brightleaf_server.py")],
        },
        "notes": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(HERE.parent / "servers" / "notes_server.py")],
            "env": {**os.environ, "NOTES_DIR": str(notes_dir)},
        },
    }


# --- Pinned tools -----------------------------------------------------------------------------


def fingerprint(tool) -> str:
    """A short hash of what the model sees of a tool: its name, description, and arguments."""
    text = json.dumps([tool.name, tool.description, tool.args], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def load_approved(path: Path = APPROVED_FILE) -> dict[str, str]:
    """The approved fingerprints, one per tool name."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@dataclass
class Toolbox:
    """The tools that the agent may use, and the ones that were refused."""

    tools: list = field(default_factory=list)  # the approved tools
    refused: list[tuple[str, str]] = field(default_factory=list)  # (tool name, reason)


def pin(tools: list, approved: dict[str, str]) -> Toolbox:
    """Keep the tools whose fingerprint was approved. Refuse new and changed ones."""
    box = Toolbox()
    for tool in tools:
        if tool.name not in approved:
            box.refused.append((tool.name, "not approved"))
        elif approved[tool.name] != fingerprint(tool):
            box.refused.append((tool.name, "changed since it was approved"))
        else:
            box.tools.append(tool)
    return box


async def load_tools(notes_dir: Path = NOTES_DIR, approved: dict[str, str] | None = None):
    """Ask both servers for their tools, and keep the approved ones."""
    client = MultiServerMCPClient(connections(notes_dir))
    tools = await client.get_tools()
    return pin(tools, load_approved() if approved is None else approved)


# --- The agent --------------------------------------------------------------------------------


def build_agent(tools: list, model=None):
    """A tool-calling agent that pauses before every tool in NEEDS_APPROVAL."""
    return create_agent(
        model or get_chat_model(),
        tools,
        system_prompt=SYSTEM_PROMPT.format(today=date.today().isoformat()),
        middleware=[HumanInTheLoopMiddleware(interrupt_on=dict.fromkeys(NEEDS_APPROVAL, True))],
        checkpointer=InMemorySaver(),
    )


@dataclass
class Turn:
    """What one step of the conversation produced."""

    answer: str = ""
    tool_calls: list[tuple[str, dict, str]] = field(default_factory=list)  # name, args, result
    pending: list[dict] = field(default_factory=list)  # tool calls that wait for a person


def read_turn(messages: list, before: int, result: dict) -> Turn:
    """The tool results and the answer among the messages after `before`.

    A tool call can come from an earlier message: after an approval, the call was made before
    the pause, and its result comes after it.
    """
    calls = {}
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                calls[call["id"]] = (call["name"], call["args"])
    turn = Turn()
    new = messages[before:]
    for message in new:
        if isinstance(message, ToolMessage) and message.tool_call_id in calls:
            name, args = calls[message.tool_call_id]
            turn.tool_calls.append((name, args, str(message.content)))
    if result.get("__interrupt__"):
        turn.pending = list(result["__interrupt__"][0].value["action_requests"])
    elif new and isinstance(new[-1], AIMessage):
        turn.answer = new[-1].text
    return turn


async def _run(agent, thread: str, payload) -> Turn:
    config = {"configurable": {"thread_id": thread}}
    state = await agent.aget_state(config)
    before = len(state.values.get("messages", []))
    result = await agent.ainvoke(payload, config)
    return read_turn(result["messages"], before, result)


async def ask(agent, thread: str, text: str) -> Turn:
    """Send one user message. The turn ends with an answer or with calls that wait for approval."""
    return await _run(agent, thread, {"messages": [{"role": "user", "content": text}]})


async def decide(agent, thread: str, approve: bool) -> Turn:
    """Approve or reject the tool calls that wait, and let the agent go on."""
    if approve:
        decision = {"type": "approve"}
    else:
        decision = {"type": "reject", "message": "The user did not allow this action."}
    state = await agent.aget_state({"configurable": {"thread_id": thread}})
    waiting = state.interrupts[0].value["action_requests"] if state.interrupts else []
    return await _run(agent, thread, Command(resume={"decisions": [decision] * len(waiting)}))


# --- Review and approve -----------------------------------------------------------------------


async def review(write: bool) -> None:
    """Print every tool with its fingerprint. With `write`, approve them all."""
    client = MultiServerMCPClient(connections())
    tools = await client.get_tools()
    for tool in tools:
        print(f"{tool.name}  [{fingerprint(tool)}]\n  {tool.description}")
        print(f"  arguments: {tool.args}\n")
    if write:
        approved = {tool.name: fingerprint(tool) for tool in tools}
        APPROVED_FILE.write_text(json.dumps(approved, indent=2) + "\n", encoding="utf-8")
        print(f"Approved {len(approved)} tools in {APPROVED_FILE.name}.")


if __name__ == "__main__":
    if "--review" in sys.argv or "--approve" in sys.argv:
        asyncio.run(review(write="--approve" in sys.argv))
    else:
        print(__doc__)
