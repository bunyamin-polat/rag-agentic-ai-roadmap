![Stage 8: Multi-Agent Systems](assets/banner.svg)

<sub>[Roadmap](../README.md) › Stage 8</sub>

# Stage 8 — Multi-Agent Systems

One agent with good tools is often enough. Before you build a team of agents, check whether a
simple pattern does the job: a chain of steps, a router, parallel branches, or an orchestrator
with workers. Then this stage builds teams of agents in three frameworks: **CrewAI**, where
agents with roles work through a list of tasks; **BeeAI**, where agents follow rules for their
tools; and **LangGraph**, with a supervisor that calls other agents.

Everything runs on your computer with Ollama.

![The path of Stage 8: four notebooks, then the Canteen Menu Planner](assets/stage_map.svg)

## What you will learn

- **Workflow patterns**: chains with gates, routing, parallel branches, and orchestrator-worker,
  built with LangGraph.
- **CrewAI**: agents with roles and goals, tasks, and a crew that runs them.
- **BeeAI**: agents with tools and memory, rules for tools, approval by a person, and
  handoffs between agents.
- **A supervisor in LangGraph**: agents as tools for another agent, a graph that plans first,
  and how the three frameworks compare on one task.

## Contents

| # | Type | Topic | Status |
| --- | --- | --- | --- |
| 1 | Notebook | [Workflow patterns](01_workflow_patterns.ipynb): a chain with a gate, a router, parallel reviewers, an orchestrator with workers | ✅ Ready |
| 2 | Notebook | [CrewAI](02_crewai.ipynb): an analyst and a planner plan a week of canteen menus; a code check, a guardrail, and the cost against one call | ✅ Ready |
| 3 | Notebook | [BeeAI](03_beeai.ipynb): an agent with tools and memory, rules for tools, a person's approval, handoffs; the three ways compared | ✅ Ready |
| 4 | Notebook | [A supervisor in LangGraph](04_langgraph_supervisor.ipynb): the BeeAI team rebuilt as a supervisor and as a graph that plans first; the three frameworks on one question | ✅ Ready |
| – | Project | [Canteen Menu Planner](menu-planner/): a crew plans a week of menus, code checks them and writes the shopping list (Gradio) | ✅ Ready |

Start with [Stage 7](../07-langgraph/) if LangGraph is new to you.

## Before you start

```bash
ollama pull gpt-oss:20b   # the model of this stage
uv sync                   # run in the repo root
```

Open a notebook and select the `.venv` Python kernel.

## Sample data

The examples use Brightleaf, the made-up company from the earlier stages. Notebook 1 uses its
service desk requests, an event announcement, and the employee handbook from
[Stage 2](../02-rag-fundamentals/data/handbook.md). Notebook 2 uses the canteen sales table
from [Stage 6](../06-ai-agents/data/canteen_sales.csv), and Notebooks 3 and 4 use both.

## What the notebooks show

![Two bar charts: the supervisor needs 7 model calls and the graph 6, and both take about the same time](assets/team_cost.png)

Notebook 4 asks two teams the same question with two parts: one about a rule and one about the
canteen. Both teams answered it right in 3 of 3 runs, at about the same cost. Every agent in a team
adds model calls, so a team must earn its cost. It does when the experts need their own rules or tools,
or when you want to check each step.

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

### CrewAI

| Term | Meaning |
| --- | --- |
| **Agent (CrewAI)** | A model with a role, a goal, a backstory, and tools. CrewAI writes them into the agent's prompt. (NB 2) |
| **Task** | A piece of work for one agent: a description of what to do and the expected output. (NB 2) |
| **Crew** | A team of agents and a list of tasks. With `Process.sequential`, the tasks run in order. (NB 2) |
| **Context (CrewAI)** | The earlier tasks whose results a task receives, such as the analyst's report for the planner. (NB 2) |
| **Guardrail (CrewAI)** | A function that checks a task's result and sends feedback, so the agent tries again. (NB 2) |
| **Event (CrewAI)** | A message that CrewAI sends while a crew runs, such as "a model call is done". (NB 2) |
| **Telemetry** | Usage data that a library sends to its makers. CrewAI sends it by default; three environment variables turn it off. (NB 2) |

### BeeAI

| Term | Meaning |
| --- | --- |
| **RequirementAgent** | BeeAI's main agent. It runs the tool loop and follows the requirements you give it. (NB 3) |
| **Final answer tool** | A built-in BeeAI tool. Every run ends with a call to it, so the answer is a tool call too. (NB 3) |
| **Tool choice** | A request to the model to call one specific tool. Ollama cannot force it, so BeeAI is told with `tool_choice_support`. (NB 3) |
| **Memory (BeeAI)** | The messages an agent keeps between runs. `UnconstrainedMemory` keeps them all. (NB 3) |
| **Requirement (BeeAI)** | A rule that decides which tools the agent may use at each step, such as "order only after reading the sales". (NB 3) |
| **AskPermissionRequirement** | A requirement that asks a person before a tool runs. A "no" stops the tool. (NB 3) |
| **Handoff** | One agent passes a task to another agent and uses its answer. `HandoffTool` turns an agent into a tool. (NB 3) |

### LangGraph supervisor

| Term | Meaning |
| --- | --- |
| **Subagent** | An agent that another agent calls like a tool. The caller sees only its final answer. (NB 4) |
| **Supervisor** | An agent whose tools are other agents. It splits the work and writes the final answer. (NB 4) |
| **Callback (LangChain)** | An object whose methods LangChain calls at events, such as the start of every model call. (NB 4) |

## Next

➡️ [Stage 9 — MCP](../09-mcp/): connecting agents to tools through the Model Context Protocol.
