"""Tests for sql_agent.py: the database, the read-only rules, the tools, and the agent loop."""

import datetime as dt
import os
from pathlib import Path

import pytest
from fakes import scripted
from langchain_core.messages import ToolMessage
from sql_agent import (
    MAX_ROWS,
    Database,
    ask,
    build_agent,
    build_database,
    make_tools,
    queries_of,
)

SCRIPT = Path(__file__).parents[2] / "data" / "brightleaf.sql"


@pytest.fixture
def database(tmp_path):
    return Database(build_database(SCRIPT, tmp_path / "brightleaf.db"))


def test_the_database_is_built_from_the_script(database):
    assert database.tables() == {
        "assignments": 26,
        "employees": 15,
        "projects": 7,
        "teams": 5,
        "vacations": 18,
    }


def test_the_database_is_rebuilt_when_the_script_is_newer(tmp_path):
    script = tmp_path / "small.sql"
    script.write_text("CREATE TABLE a (x INTEGER); INSERT INTO a VALUES (1);")
    path = build_database(script, tmp_path / "small.db")
    script.write_text("CREATE TABLE b (y INTEGER);")
    later = path.stat().st_mtime + 10
    os.utime(script, (later, later))

    assert list(Database(build_database(script, path)).tables()) == ["b"]


def test_a_select_returns_a_markdown_table(database):
    result = database.query("SELECT name, lead FROM teams WHERE floor = 4 ORDER BY name;")
    assert result == "| name | lead |\n| --- | --- |\n| Finance | Hana |\n| Marketing | Priya |"


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM teams",
        "INSERT INTO teams VALUES ('Legal', 5, 'Ada')",
        "DROP TABLE teams",
        "SELECT 1; DELETE FROM teams",
    ],
)
def test_only_a_single_select_is_allowed(database, sql):
    assert database.query(sql).startswith("Error: only a single SELECT")
    assert database.tables()["teams"] == 5


def test_the_read_only_file_stops_a_write_that_passes_the_first_check(database):
    result = database.query("WITH x AS (SELECT 1) DELETE FROM teams")
    assert result.startswith("Error:") and "readonly" in result
    assert database.tables()["teams"] == 5


def test_errors_empty_results_and_long_results(database):
    assert database.query("SELECT salary FROM employees").startswith("Error: no such column")
    assert database.query("SELECT * FROM teams WHERE floor = 9") == "The query returned no rows."
    many = database.query(
        "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 60) "
        "SELECT i FROM n"
    )
    assert many.endswith(f"(only the first {MAX_ROWS} rows)")


def test_describe_shows_columns_and_rows(database):
    text = database.describe("teams")
    assert text.startswith("Columns of teams: name (TEXT), floor (INTEGER), lead (TEXT)")
    assert "| Product | 3 | Mia |" in text
    assert database.describe("salaries") == "Error: there is no table named salaries."


def test_the_tools_and_their_schemas(database):
    list_tables, describe_table, run_query = make_tools(database)
    assert [t.name for t in (list_tables, describe_table, run_query)] == [
        "list_tables",
        "describe_table",
        "run_query",
    ]
    assert describe_table.args["table"]["enum"] == list(database.tables())
    assert "teams: 5 rows" in list_tables.invoke({})


def test_the_agent_runs_the_query_and_answers(database):
    model = scripted("SELECT COUNT(*) FROM employees WHERE team = 'Engineering'", "= 5 people.")
    agent = build_agent(database, model=model, today=dt.date(2026, 6, 1))

    answer, queries = ask(agent, "How many people work in Engineering?")

    assert answer == "5 people."
    assert queries == ["SELECT COUNT(*) FROM employees WHERE team = 'Engineering'"]


def test_the_tool_result_reaches_the_model_and_history_is_passed(database):
    model = scripted("SELECT name FROM projects WHERE id = 2", "= LeafSync.")
    agent = build_agent(database, model=model)
    history = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello! Ask me about Brightleaf."},
    ]

    result = agent.invoke({"messages": [*history, {"role": "user", "content": "Project 2?"}]})

    tool_results = [m.content for m in result["messages"] if isinstance(m, ToolMessage)]
    assert tool_results == ["| name |\n| --- |\n| LeafSync |"]
    assert queries_of(result["messages"]) == ["SELECT name FROM projects WHERE id = 2"]
    assert ask(build_agent(database, model=scripted("= Hi.")), "Hi", history) == ("Hi.", [])
