# Stage 6 — AI Agents

In the earlier stages, a model only wrote text. In this stage it uses **tools**: Python
functions that it may ask you to run. A model that calls tools in a loop until it can answer
is an **agent**. It can look up data the model cannot know, compute exactly, query a database,
and draw charts.

Everything runs on your computer with Ollama.

![Stage 6 path](assets/stage_map.svg)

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
| 3 | Notebook | Data agents: questions about tables, charts from fixed tools or model-written code | 🔜 Coming soon |
| – | Project | SQL agent: questions in plain English about a made-up company database (Gradio) | 🔜 Coming soon |
| – | Project | Chart agent: ask for a chart of a CSV file (Gradio) | 🔜 Coming soon |

Start with [Stage 1](../01-llm-foundations/) if chat models and prompts are new to you.

## Before you start

```bash
ollama pull gpt-oss:20b   # the agent model
ollama pull qwen3:1.7b    # a small model for comparisons
uv sync                   # run in the repo root
```

Open a notebook and select the `.venv` Python kernel.

## Sample data

The examples use Brightleaf, the made-up company from the earlier stages. Notebook 1 keeps a few
employees and their vacation days in a small Python table. All names and numbers are made up.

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

## Next

➡️ Stage 7 — LangGraph (coming soon): agents as graphs with state, reflection, and ReAct.
