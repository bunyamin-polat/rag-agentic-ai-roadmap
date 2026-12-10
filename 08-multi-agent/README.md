# Stage 8 — Multi-Agent Systems

One agent with good tools is often enough. Before you build a team of agents, check whether a
simple pattern does the job: a chain of steps, a router, parallel branches, or an orchestrator
with workers. Then this stage builds teams of agents with two frameworks: **CrewAI**, where
agents with roles work through a list of tasks, and **BeeAI**.

Everything runs on your computer with Ollama.

![Stage 8 path](assets/stage_map.svg)

## What you will learn

- **Workflow patterns**: chains with gates, routing, parallel branches, and orchestrator-worker,
  built with LangGraph.
- **CrewAI**: agents with roles and goals, tasks, and a crew that runs them.
- **BeeAI**: agents, tools, memory, and workflows, and how the three ways compare.

## Contents

| # | Type | Topic | Status |
| --- | --- | --- | --- |
| 1 | Notebook | [Workflow patterns](01_workflow_patterns.ipynb): a chain with a gate, a router, parallel reviewers, an orchestrator with workers | ✅ Ready |
| 2 | Notebook | CrewAI: agents, tasks, crews, tools, structured output | 🔜 Coming soon |
| 3 | Notebook | BeeAI: agents, tools, memory, workflows; the three ways compared | 🔜 Coming soon |
| – | Project | Canteen menu planner: a crew plans a week of menus, checks them, and writes the shopping list (Gradio) | 🔜 Coming soon |

Start with [Stage 7](../07-langgraph/) if LangGraph is new to you.

## Before you start

```bash
ollama pull gpt-oss:20b   # the model of this stage
uv sync                   # run in the repo root
```

Open a notebook and select the `.venv` Python kernel.

## Sample data

The examples use Brightleaf, the made-up company from the earlier stages: its service desk
requests, an event announcement, and the employee handbook from
[Stage 2](../02-rag-fundamentals/data/handbook.md).

## Key terms

The notebook in brackets is where each term is explained in detail.

### Workflow patterns

| Term | Meaning |
| --- | --- |
| **Prompt chaining** | A task split into fixed steps, where each model call works on the output of the one before. (NB 1) |
| **Gate** | A check in code between two steps that stops the chain when an output is not good enough. (NB 1) |
| **Routing** | A first step classifies the input and sends it to one of several handlers. (NB 1) |
| **Parallel branches** | Several nodes that start from the same state and whose results are merged at the end. (NB 1) |
| **Orchestrator-worker** | A model splits a task into subtasks at run time, a worker handles each one, and a last step joins the results. (NB 1) |
| **Send** | LangGraph's way to start one node run per item, such as one worker per planned subtask. (NB 1) |
| **Evaluator-optimizer** | One model writes, another checks, in a loop; Stage 7's reflection. (NB 1) |

## Next

➡️ Stage 9 — MCP (coming soon): connecting agents to tools through the Model Context Protocol.
