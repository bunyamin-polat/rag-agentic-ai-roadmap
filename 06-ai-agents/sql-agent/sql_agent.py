"""An agent that answers questions about a SQLite database, and can only read it.

* **Tools** (Notebooks 1 and 2): `list_tables`, `describe_table` (columns and a few rows), and
  `run_query` (one SELECT query). The agent looks at the tables first, then writes SQL.
* **Read-only, twice.** `run_query` accepts only a single SELECT or WITH statement, and the
  database file is opened in SQLite's read-only mode. If the first check is fooled, the second
  one still refuses every write.
* **Errors as messages** (Notebook 2): a failing query comes back as text, so the agent can fix
  its SQL. A limit on model calls stops an agent that keeps trying.

This module has no web UI code, so it can be tested without Gradio or Ollama (see tests/).
"""

import datetime as dt
import re
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, wrap_tool_call
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from roadmap import get_chat_model

MAX_ROWS = 50
MAX_MODEL_CALLS = 12
SELECT_ONLY = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)

SYSTEM_PROMPT = (
    "You answer questions about Brightleaf, a company, from its SQLite database. First look at "
    "the tables you need with list_tables and describe_table, then answer with SELECT queries "
    "through run_query. Every condition in the question (a project, a person, a team, a status) "
    "must be in the query. Take every name and number from the query results, never from memory. "
    "You can only read the database: if you are asked to change data, say that you can only read "
    "it. "
    "If the database does not hold the answer, say so in one sentence. If the question is "
    "unclear, ask one short question to clarify instead of guessing. Keep the answer short. "
    "Today is {today}."
)


def build_database(script: Path, path: Path) -> Path:
    """Create the database file from the SQL script, if it is missing or older than the script."""
    if path.exists() and path.stat().st_mtime >= script.stat().st_mtime:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    with sqlite3.connect(path) as connection:
        connection.executescript(script.read_text(encoding="utf-8"))
    return path


def markdown_table(columns: Sequence[str], rows: Sequence[Sequence]) -> str:
    """The rows of a query as a Markdown table."""
    lines = ["| " + " | ".join(columns) + " |", "|" + " --- |" * len(columns)]
    lines += ["| " + " | ".join(str(value) for value in row) + " |" for row in rows]
    return "\n".join(lines)


class Database:
    """A SQLite file that is only ever opened for reading."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)

    def tables(self) -> dict[str, int]:
        """Every table and its number of rows."""
        with self._connect() as connection:
            names = [
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
                )
            ]
            return {
                name: connection.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
                for name in names
            }

    def describe(self, table: str, sample: int = 3) -> str:
        """The columns of a table with their types, and a few rows as examples."""
        if table not in self.tables():
            return f"Error: there is no table named {table}."
        with self._connect() as connection:
            columns = connection.execute(f'PRAGMA table_info("{table}")').fetchall()
            cursor = connection.execute(f'SELECT * FROM "{table}" LIMIT {sample}')
            rows = cursor.fetchall()
        described = ", ".join(f"{c[1]} ({c[2]})" for c in columns)
        names = [c[1] for c in columns]
        return f"Columns of {table}: {described}\n\nFirst rows:\n{markdown_table(names, rows)}"

    def query(self, sql: str) -> str:
        """Run one read-only query. Returns a Markdown table, or an error as text."""
        statement = sql.strip().rstrip(";").strip()
        if not SELECT_ONLY.match(statement) or ";" in statement:
            return "Error: only a single SELECT (or WITH ... SELECT) query is allowed."
        try:
            with self._connect() as connection:
                cursor = connection.execute(statement)
                rows = cursor.fetchmany(MAX_ROWS + 1)
                columns = [d[0] for d in cursor.description or []]
        except sqlite3.Error as error:
            return f"Error: {error}"
        if not rows:
            return "The query returned no rows."
        note = f"\n(only the first {MAX_ROWS} rows)" if len(rows) > MAX_ROWS else ""
        return markdown_table(columns, rows[:MAX_ROWS]) + note


def make_tools(database: Database) -> list:
    """The three tools of the agent, bound to one database."""
    table_names = tuple(database.tables())

    @tool
    def list_tables() -> str:
        """List the tables of the database with their number of rows."""
        return "\n".join(f"{name}: {count} rows" for name, count in database.tables().items())

    @tool
    def describe_table(table: Literal[table_names]) -> str:  # type: ignore[valid-type]
        """Show the columns of one table, with their types and the first rows."""
        return database.describe(table)

    @tool
    def run_query(sql: str) -> str:
        """Run one SQLite SELECT query and return the result as a table (at most 50 rows).

        Args:
            sql: A single SELECT statement in the SQLite dialect.
        """
        return database.query(sql)

    return [list_tables, describe_table, run_query]


@wrap_tool_call
def errors_as_messages(request, handler):
    """Send any tool error to the model as the tool's result, instead of stopping the agent."""
    try:
        return handler(request)
    except Exception as error:  # the model should read it
        return ToolMessage(content=f"Error: {error}", tool_call_id=request.tool_call["id"])


def build_agent(database: Database, model=None, today: dt.date | None = None):
    """The SQL agent: the tools, the rules, error handling, and a limit on model calls."""
    middleware: list = [
        errors_as_messages,
        ModelCallLimitMiddleware(run_limit=MAX_MODEL_CALLS, exit_behavior="end"),
    ]
    return create_agent(
        model or get_chat_model(max_tokens=4096),
        tools=make_tools(database),
        system_prompt=SYSTEM_PROMPT.format(today=(today or dt.date.today()).isoformat()),
        middleware=middleware,
    )


def queries_of(messages: Sequence) -> list[str]:
    """The SQL of every run_query call in an agent run, in order."""
    return [
        call["args"].get("sql", "")
        for message in messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
        if call["name"] == "run_query"
    ]


def ask(agent, question: str, history: Sequence[dict] = ()) -> tuple[str, list[str]]:
    """Ask the agent. `history` is the chat so far as {"role", "content"} messages.

    Returns the answer and the SQL queries that the agent ran for it.
    """
    result = agent.invoke({"messages": [*history, {"role": "user", "content": question}]})
    new = result["messages"][len(history) + 1 :]
    return str(result["messages"][-1].content).strip(), queries_of(new)
