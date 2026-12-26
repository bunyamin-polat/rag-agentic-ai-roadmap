"""An MCP server for the Brightleaf employee handbook: two tools, two resources, and a prompt.

Run it over stdio, the default (a client starts it as a subprocess):

    uv run python 09-mcp/servers/handbook_server.py

Or over HTTP, at http://127.0.0.1:8001/mcp:

    uv run python 09-mcp/servers/handbook_server.py --http
"""

import re
import sys
from collections import Counter
from pathlib import Path

from mcp.server.fastmcp import FastMCP

HANDBOOK = Path(__file__).parents[2] / "02-rag-fundamentals" / "data" / "handbook.md"


def load_sections() -> dict[str, tuple[str, str]]:
    """Each section by its slug ("remote-work"): its title and its text."""
    text = HANDBOOK.read_text(encoding="utf-8")
    sections = {}
    for part in text.split("\n## ")[1:]:
        title = part.splitlines()[0].split(". ", 1)[1]
        sections[title.lower().replace(" ", "-")] = (title, "## " + part.strip())
    return sections


SECTIONS = load_sections()
# Words that say nothing about a topic. Short words such as "in" or "of" are skipped too.
COMMON = {"the", "and", "for", "are", "can", "how", "what", "when", "does", "with", "you", "your"}


def words(text: str) -> list[str]:
    """The words of a text in small letters, without punctuation."""
    return re.findall(r"[a-z0-9]+", text.lower())


WORD_COUNTS = {slug: Counter(words(text)) for slug, (_, text) in SECTIONS.items()}

mcp = FastMCP("brightleaf-handbook", host="127.0.0.1", port=8001, log_level="WARNING")


@mcp.tool()
def search_handbook(query: str) -> str:
    """Return the two handbook sections that best match a short topic query, like "overtime"."""
    asked = {w for w in words(query) if len(w) > 2 and w not in COMMON}
    scores = {slug: sum(counts[w] for w in asked) for slug, counts in WORD_COUNTS.items()}
    ranked = sorted(scores, key=lambda slug: scores[slug], reverse=True)
    best = [slug for slug in ranked if scores[slug]][:2]
    if not best:
        return "No section matches this query."
    return "\n\n".join(SECTIONS[slug][1] for slug in best)


@mcp.tool()
def read_section(slug: str) -> str:
    """Read one handbook section by its slug, such as "remote-work" or "expenses-and-travel"."""
    if slug not in SECTIONS:
        return f"No section {slug!r}. Slugs: {', '.join(SECTIONS)}"
    return SECTIONS[slug][1]


@mcp.resource("handbook://sections")
def section_list() -> str:
    """The slug and the title of every section."""
    return "\n".join(f"{slug}: {title}" for slug, (title, _) in SECTIONS.items())


@mcp.resource("handbook://sections/{slug}")
def section(slug: str) -> str:
    """The text of one section."""
    return read_section(slug)


@mcp.prompt()
def explain_rule(topic: str) -> str:
    """A prompt that asks for a short explanation of one handbook rule for a new employee."""
    return (
        f"Explain Brightleaf's rule on {topic} to a new employee in three short sentences. "
        "Search the handbook first, and use only what it says."
    )


if __name__ == "__main__":
    mcp.run(transport="streamable-http" if "--http" in sys.argv else "stdio")
