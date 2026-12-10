"""Offline tests for the MCP servers of Stage 9: their tools, and one round trip over MCP."""

import canteen_server
import handbook_server
import notes_server
import pandas as pd
import pytest
from mcp.shared.memory import create_connected_server_and_client_session


@pytest.fixture
def notes(tmp_path, monkeypatch):
    monkeypatch.setattr(notes_server, "NOTES", tmp_path)
    (tmp_path / "meeting.txt").write_text("Next meeting: 16 December.", encoding="utf-8")
    return tmp_path


def test_search_counts_whole_words_only():
    # "in" and "the" say nothing about a topic; "overtime" decides.
    assert handbook_server.search_handbook("overtime paid in the cash").startswith(
        "## 1. Working hours"
    )
    assert handbook_server.search_handbook("in on at") == "No section matches this query."


def test_search_ignores_punctuation():
    assert "28 vacation days" in handbook_server.search_handbook("vacation?")


def test_read_section_names_the_slugs_for_an_unknown_one():
    assert handbook_server.read_section("vacation").startswith("## 3. Vacation")
    assert "remote-work" in handbook_server.read_section("holidays")


def test_notes_can_be_listed_read_written_and_deleted(notes):
    assert notes_server.write_note("todo.txt", "Book a room.") == "Saved todo.txt."
    assert notes_server.list_notes() == ["meeting.txt", "todo.txt"]
    assert notes_server.read_note("todo.txt") == "Book a room."
    assert notes_server.delete_note("todo.txt") == "Deleted todo.txt."
    assert notes_server.read_note("todo.txt") == "No note 'todo.txt'."


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("../../.env", "outside the notes folder"),
        ("/etc/passwd", "outside the notes folder"),
        ("sub/a.txt", "not a note name"),
        (".DS_Store", "not a note name"),
        ("script.sh", "not a note name"),
    ],
)
def test_notes_refuse_every_other_path(notes, name, reason):
    with pytest.raises(ValueError, match=reason):
        notes_server.write_note(name, "x")
    assert sorted(p.name for p in notes.iterdir()) == ["meeting.txt"]


def test_monthly_portions_match_the_data():
    sales = canteen_server.sales
    curry = sales[sales["dish"] == "Chickpea curry"]
    march = int(curry[pd.to_datetime(curry["date"]).dt.month == 3]["portions"].sum())

    lines = canteen_server.monthly_portions("chickpea curry").splitlines()

    assert len(lines) == 6 and lines[2] == f"March: {march}"
    assert canteen_server.monthly_portions("Pizza").startswith("No dish 'Pizza'.")


@pytest.mark.anyio
async def test_the_handbook_server_speaks_mcp():
    async with create_connected_server_and_client_session(handbook_server.mcp._mcp_server) as s:
        tools = {tool.name for tool in (await s.list_tools()).tools}
        result = await s.call_tool("read_section", {"slug": "sick-leave"})
        prompt = await s.get_prompt("explain_rule", {"topic": "overtime"})

    assert tools == {"search_handbook", "read_section"}
    assert result.content[0].text.startswith("## 4. Sick leave")
    assert "rule on overtime" in prompt.messages[0].content.text


@pytest.fixture
def anyio_backend():
    return "asyncio"
