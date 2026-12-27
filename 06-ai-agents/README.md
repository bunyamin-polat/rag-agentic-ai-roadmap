![Stage 6: AI Agents](assets/banner.svg)

<sub>[Roadmap](../README.md) › Stage 6</sub>

# Stage 6 — AI Agents

In the earlier stages, a model only wrote text. In this stage it uses **tools**: Python
functions that it may ask you to run. A model that calls tools in a loop until it can answer
is an **agent**. It can look up data the model cannot know, compute exactly, query a database,
and draw charts.

Everything runs on your computer with Ollama.

![The path of Stage 6: three notebooks, then two projects](assets/stage_map.svg)

## What you will learn

- **Tool calling**: describe a function to the model, run the tool call it sends, and send the
  result back.
- **The agent loop**: repeat until the model answers, with a step limit and errors it can read.
- **Agents with LangChain**: the same loop, ready-made.
- **Data agents**: questions about tables, and charts, with fixed tools or with code that the
  model writes.

## Contents

| # | Type | Topic | Status |
| --- | --- | --- | --- |
| 1 | Notebook | [Tool calling](01_tool_calling.ipynb): schemas, tool calls, the agent loop by hand, errors, LangChain tools | ✅ Ready |
| 2 | Notebook | [Agents with LangChain](02_langchain_agents.ipynb): `create_agent`, typed arguments, a tool that changes data, crashes, limits, structured answers | ✅ Ready |
| 3 | Notebook | [Data agents](03_data_agents.ipynb): fixed tools and a code tool on the same six questions, charts both ways, a restricted runner and its limits | ✅ Ready |
| – | Project | [SQL Agent](sql-agent/): questions in plain English about a made-up company database (Gradio) | ✅ Ready |
| – | Project | [Chart Agent](chart-agent/): ask for a chart of a CSV file (Gradio) | ✅ Ready |

Start with [Stage 1](../01-llm-foundations/) if chat models and prompts are new to you.

## Before you start

```bash
ollama pull gpt-oss:20b   # the agent model
ollama pull qwen3:1.7b    # a small model for comparisons
uv sync                   # run in the repo root
```

Open a notebook and select the `.venv` Python kernel.

## Sample data

The examples use Brightleaf, the made-up company from the earlier stages. Notebooks 1 and 2 keep
a few employees and their vacation days in a small Python table.

[`data/canteen_sales.csv`](data/canteen_sales.csv) holds the sales of Brightleaf's canteen: every
weekday from January to June 2026, eight dishes, their price, and the portions sold (1,032
rows). The numbers come from a random generator with a fixed seed. It has a few built-in
patterns: the soup sells best in winter, the curry and the falafel bowl sell a little more almost
every month, and salmon sells best on Fridays.

[`data/brightleaf.sql`](data/brightleaf.sql) creates the database of the SQL agent project: five
teams, 15 employees, 7 projects, who works on which project, and the vacations of 2026. All
names and numbers are made up.

## What the notebooks show

![Two bar charts: with the tool, the small model goes from 0 of 5 to 5 of 5 right answers, and both models need less time](assets/tools_help.png)

Notebook 1 asks two models for five large multiplications. Without a tool, the small model gets
none of them right. With a `multiply` tool, it gets all five, in a fraction of the time. The
large model is right either way, but the tool saves it the long thinking.

Notebook 3 asks two data agents the same six questions. Neither gets all six right. The fixed
tools compute correctly but cannot answer everything. The code tool can answer almost anything,
but its code sometimes answers another question, without an error.

## Key terms

The notebook in brackets is where each term is explained in detail.

### Tools and agents

| Term | Meaning |
| --- | --- |
| **Tool** | A function that the model may ask you to run. The model sees only its schema, never its code. (NB 1) |
| **Schema** | The description of a tool that the model reads: its name, what it does, and its parameters with their types (JSON Schema). (NB 1) |
| **Tool calling** | The model answers with a request (a tool name and arguments) instead of text. Your code runs the tool and sends the result back in a `tool` message. (NB 1) |
| **Agent** | A model that runs in a loop: it calls tools, reads their results, and decides again, until it can answer. (NB 1) |
| **Agent loop** | The code around the model that runs the tool calls and sends the results back, until the model answers in text. (NB 1) |
| **Step limit** | The largest number of rounds the loop may run, so a model that keeps calling tools cannot loop forever. (NB 1) |
| **System prompt** | The first message of a run, with rules for the whole run, such as "use the tools; never guess a number". (NB 2) |
| **Enum** | A fixed list of allowed values in a schema. A `Literal` type in Python becomes one, and the arguments are checked against it before the tool runs. (NB 2) |
| **Middleware** | Code that runs around each model call or tool call of an agent: it can catch errors, change requests, or stop the run. (NB 2) |
| **Structured response** | The agent's answer as a filled Pydantic model instead of text (`response_format`). (NB 2) |

### Data agents

| Term | Meaning |
| --- | --- |
| **Data agent** | An agent that answers questions about a table with tools that compute the answer, instead of reading the table in its prompt. (NB 3) |
| **Fixed tool** | A tool that does one known thing, such as "total per month"; the model only picks its parameters from fixed lists. (NB 3) |
| **Code tool** | A tool that runs code the model writes. Flexible, but the code can be wrong without an error, and it can do harm. (NB 3) |
| **Sandbox** | A closed place to run untrusted code, without access to your files, network, or secrets, such as a separate container. A restricted `exec()` is not one. (NB 3) |

### Projects

| Term | Meaning |
| --- | --- |
| **Read-only mode** | Opening a database so that no query can change it; SQLite does it with `mode=ro`. A second guard next to the check for `SELECT`. (SQL agent) |
| **Calendar order** | Months and weekdays sorted as in a calendar, not by name or by size. (chart agent) |

## Next

➡️ [Stage 7 — LangGraph](../07-langgraph/): agents as graphs with state, reflection, and ReAct.
