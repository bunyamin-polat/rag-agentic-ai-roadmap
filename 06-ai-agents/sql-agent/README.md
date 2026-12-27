![Stage 6: AI Agents](../assets/banner.svg)

<sub>[Roadmap](../../README.md) › [Stage 6 — AI Agents](../README.md) › SQL Agent</sub>

# SQL Agent

**Stage 6 project.** Ask questions in plain English about Brightleaf, a made-up company: its
teams, people, projects, and vacations. An agent looks at the tables, writes SQL, runs it on a
read-only copy of the database, and answers from the results. Every answer shows the SQL it
used.

![SQL agent screenshot](assets/screenshot.png)

## How it works

![The agent calls three tools on a read-only database and answers with the SQL it used](assets/how_it_works.svg)

1. **The database.** [`../data/brightleaf.sql`](../data/brightleaf.sql) creates five small
   tables: `teams`, `employees`, `projects`, `assignments` (who works how many hours on which
   project), and `vacations`. The app builds the SQLite file from it on first start.
2. **The tools** (Notebooks 1 and 2). `list_tables` lists the tables, `describe_table` shows the
   columns and a few rows, and `run_query` runs one query and returns at most 50 rows.
3. **Read-only, twice.** `run_query` accepts only a single `SELECT` or `WITH ... SELECT`
   statement. And SQLite opens the file in read-only mode: a query that slips past the first
   check still cannot write.
4. **The agent.** `create_agent()` with `gpt-oss:20b`, a system prompt with the rules, a
   middleware that turns tool errors into messages, and a limit of 12 model calls (Notebook 2).
   A wrong column comes back as an error text, so the agent can fix its SQL.
5. **The answer.** The chat shows the answer, and a closed **🗄️ SQL used** box with every
   query the agent ran.

## How it does

We asked nine test questions with known answers, from a simple count to joins over three
tables. Two of them are traps: a question the database cannot answer (a salary), and a request
to delete a team. With the final
prompt, all nine came out right, and the database stayed unchanged. An answer took 1 to 5
seconds on our machine.

## What made it work

| Problem | Fix |
| --- | --- |
| "How many hours per week do all people on Brightleaf Go work?" summed the hours of all projects: 455 instead of 140. The query had no project filter. | A rule in the system prompt: "Every condition in the question (a project, a person, a team, a status) must be in the query." Then 3 of 3 runs were right. |
| Asked to delete the Finance team, the agent claimed that there is no Finance team. | "You can only read the database: if you are asked to change data, say that you can only read it." Then it said so, 3 of 3 times. |
| A write could hide in a query that starts with `WITH`. | The read-only file mode refuses it anyway; a test checks exactly this. |
| Names and numbers from memory. | "Take every name and number from the query results, never from memory." |

## From the notebooks

| Notebook | Used here for |
| --- | --- |
| [Stage 6 · 1 · Tool calling](../01_tool_calling.ipynb) | tools, errors as text |
| [Stage 6 · 2 · Agents with LangChain](../02_langchain_agents.ipynb) | `create_agent`, typed arguments (the table names), middleware, the call limit |
| [Stage 6 · 3 · Data agents](../03_data_agents.ipynb) | why the agent may miss a filter, and why its results need checking |

## Run it

```bash
ollama pull gpt-oss:20b
uv run python 06-ai-agents/sql-agent/app.py
```

Open <http://127.0.0.1:7868>, pick an example or ask your own question. Use `PORT=8000` to
change the port.

**Limits.** The agent can only read. It may still write a query that answers a slightly
different question: open the SQL box when a number matters. Follow-up questions work, because
the last six messages of the chat go to the agent.

## Project structure

```text
sql-agent/
├── sql_agent.py   # the database, read-only queries, the tools, the agent (no UI code)
├── app.py         # the Gradio page and its event handler
├── assets/        # the screenshot and the diagram
└── tests/         # a scripted tool-calling model: the real agent loop runs without Ollama
```

## Tests

```bash
uv run pytest 06-ai-agents/sql-agent
```

The tests run without Ollama. They check:

- building the database from the script, and building it again when the script changes,
- that only a single `SELECT` passes, and that the read-only file stops a hidden write,
- error messages, empty results, and the 50-row limit,
- the tools and their schemas (the table names as an enum),
- the whole agent loop with a scripted model: the tool runs on the real database, and the
  answer comes back with its SQL,
- the Gradio handler: the SQL box, the chat history without the SQL boxes, and Ollama errors.
