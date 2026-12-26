# Stage 7 — LangGraph

The agents of Stage 6 ran one fixed loop: model, tools, model. Real workflows have more shape:
a request goes one of several ways, a draft is checked and improved, a step waits for a person,
and a stopped run continues later. **LangGraph** describes such a workflow as a graph of steps
that share a state.

Everything runs on your computer with Ollama.

![Stage 7 path](assets/stage_map.svg)

## What you will learn

- **Graphs**: state, nodes, edges, and conditional edges; reducers that merge updates.
- **Memory and pauses**: a checkpointer that saves every step, and an interrupt that waits for
  a person.
- **Reflection**: a model that criticizes and improves its own draft, also with facts from a
  search.
- **ReAct as a graph**: the agent loop of Stage 6, built by hand from nodes and edges.

## Contents

| # | Type | Topic | Status |
| --- | --- | --- | --- |
| 1 | Notebook | [LangGraph basics](01_langgraph_basics.ipynb): a vacation request workflow with branches, a log, a checkpointer, and a manager's approval | ✅ Ready |
| 2 | Notebook | [Reflection](02_reflection.ipynb): a model critic and a code critic on house-style rules; a critic that searches the handbook for missing facts | ✅ Ready |
| 3 | Notebook | [ReAct as a graph](03_react.ipynb): the agent loop by hand, `create_agent`, the recursion limit, an approval step | ✅ Ready |
| – | Project | [DocChat](docchat/): questions about your documents, with relevance check, research, and verification (Gradio) | ✅ Ready |

Start with [Stage 6](../06-ai-agents/) if tools and agents are new to you.

## Before you start

```bash
ollama pull gpt-oss:20b        # the model of this stage
ollama pull nomic-embed-text   # for the handbook search (Notebooks 2 and 3) and DocChat
uv sync                        # run in the repo root
```

Open a notebook and select the `.venv` Python kernel.

## Sample data

The examples use Brightleaf, the made-up company from the earlier stages. Notebook 1 keeps the
vacation days of six made-up employees in a small Python table. Notebooks 2 and 3 search the
Brightleaf handbook from [Stage 2](../02-rag-fundamentals/data/handbook.md).

## Key terms

The notebook in brackets is where each term is explained in detail.

### Graphs

| Term | Meaning |
| --- | --- |
| **Graph** | A workflow as steps (nodes) and the ways between them (edges). (NB 1) |
| **State** | The data that travels through a graph; here a `TypedDict` that all nodes share. (NB 1) |
| **Node** | One step: a function that gets the state and returns the fields it changes. (NB 1) |
| **Edge** | The way from one node to the next. A **conditional edge** calls a function that picks the next node from the state. (NB 1) |
| **Reducer** | The rule for merging a node's update into a field, such as adding to a list instead of replacing it. (NB 1) |
| **Checkpointer** | A store that saves the state after every step, so a run can be looked at, paused, and continued. (NB 1) |
| **Thread** | One run or conversation, with its own saved state, chosen with a `thread_id`. (NB 1) |
| **Interrupt** | A pause inside a node that waits for input from outside, usually a person, and continues with `Command(resume=...)`. The node then runs again from its first line. (NB 1) |

### Reflection

| Term | Meaning |
| --- | --- |
| **Reflection** | A loop in which a draft is criticized and revised, until no problems are left or a round limit is reached. (NB 2) |
| **Critic** | The step that checks a draft: a model with the rules in its prompt, or code that checks each rule exactly. (NB 2) |
| **Round limit** | The largest number of revisions. Needed, because a revision can also make a draft worse. (NB 2) |
| **Reflection with a search** | The critic names missing facts, a search finds them, and the revision cites them. (NB 2) |
| **Reflexion** | An agent writes down what went wrong in an attempt, keeps the note in its memory, and tries again. (NB 2) |

### ReAct

| Term | Meaning |
| --- | --- |
| **ReAct** | Reason and act: the model reasons, calls a tool, observes the result, and repeats until it can answer. (NB 3) |
| **Tool node** | A node that runs every tool call of the last model message and returns the tool messages (`ToolNode`). (NB 3) |
| **Recursion limit** | The largest number of steps that one run of a graph may take; LangGraph counts the start as a step too. (NB 3) |

### Projects

| Term | Meaning |
| --- | --- |
| **Relevance check** | A step before the answer that asks whether the found chunks cover the question at all; if not, the workflow ends with one fixed sentence. (DocChat) |
| **Verification step** | A step after the answer that checks every statement against the sources and sends problems back as feedback. (DocChat) |

## Next

➡️ [Stage 8 — Multi-Agent Systems](../08-multi-agent/): prompt chaining, orchestrators and workers,
and frameworks for teams of agents.
