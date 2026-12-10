"""An MCP server for personal notes: tools that read and that change files in one folder.

The folder comes from the NOTES_DIR environment variable. Every path is checked, so the tools
cannot reach a file outside that folder.

    NOTES_DIR=/path/to/notes uv run python 09-mcp/servers/notes_server.py
"""

import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

NOTES = Path(os.environ.get("NOTES_DIR", "notes")).resolve()
NOTES.mkdir(parents=True, exist_ok=True)

mcp = FastMCP("notes", log_level="WARNING")


def note_path(name: str) -> Path:
    """The path of a note: one .txt file right in the notes folder. Anything else is refused."""
    path = (NOTES / name).resolve()
    if not path.is_relative_to(NOTES):
        raise ValueError(f"Access denied: {name!r} is outside the notes folder.")
    if Path(name).name != name or not name.endswith(".txt"):
        raise ValueError(f"Access denied: {name!r} is not a note name, such as 'meeting.txt'.")
    return path


@mcp.tool()
def list_notes() -> list[str]:
    """The names of all notes."""
    return sorted(p.name for p in NOTES.glob("*.txt"))


@mcp.tool()
def read_note(name: str) -> str:
    """Read one note by its name, such as "meeting.txt"."""
    path = note_path(name)
    if not path.is_file():
        return f"No note {name!r}."
    return path.read_text(encoding="utf-8")


@mcp.tool()
def write_note(name: str, text: str) -> str:
    """Write a note. An existing note with the same name is replaced."""
    note_path(name).write_text(text, encoding="utf-8")
    return f"Saved {name}."


@mcp.tool()
def delete_note(name: str) -> str:
    """Delete one note by its name."""
    path = note_path(name)
    if not path.is_file():
        return f"No note {name!r}."
    path.unlink()
    return f"Deleted {name}."


if __name__ == "__main__":
    mcp.run()
