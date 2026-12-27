![Stage 9: MCP](assets/banner.svg)

<sub>[Roadmap](../README.md) › Stage 9</sub>

# Stage 9 — MCP

In Stage 6, every tool was a function inside the agent's own program. The **Model Context
Protocol (MCP)** moves tools into separate programs, called servers. Any app that speaks MCP
can then use them: your agent, a chat app, or an editor. This stage builds MCP servers,
connects agents to them, and looks at the security risks that come with tools from other
programs.

Everything runs on your computer with Ollama.

![The path of Stage 9: three notebooks, then the Brightleaf MCP server and assistant](assets/stage_map.svg)

## What you will learn

- **MCP basics**: hosts, clients, and servers; tools, resources, and prompts; the JSON-RPC
  messages; a server with FastMCP.
- **MCP and agents**: MCP tools in a LangGraph agent, several servers at once, and the HTTP
  transport.
- **MCP security**: permissions, approval by a person, prompt injection through tools, and
  least privilege.

## Contents

| # | Type | Topic | Status |
| --- | --- | --- | --- |
| 1 | Notebook | [MCP basics](01_mcp_basics.ipynb): a handbook server, the messages on the wire, the Python client, and a model that calls an MCP tool | ✅ Ready |
| 2 | Notebook | [MCP and agents](02_mcp_agents.ipynb): one agent with tools from two servers (stdio and HTTP), sessions, resources and prompts | ✅ Ready |
| 3 | Notebook | [MCP security](03_mcp_security.ipynb): a note that injects instructions, a server that poisons a tool description, and the defenses that hold | ✅ Ready |
| – | Project | [Brightleaf MCP Server and Assistant](brightleaf-mcp/): handbook and canteen tools, pinned tool descriptions, and a chat agent that asks before it writes (Gradio) | ✅ Ready |

Start with [Stage 6](../06-ai-agents/) if tool calling is new to you.

## Before you start

```bash
ollama pull gpt-oss:20b   # the model of this stage
uv sync                   # run in the repo root
```

Open a notebook and select the `.venv` Python kernel.

> 💡 This stage uses the official `mcp` package, version 1.30, and the protocol version
> `2025-11-25`. CrewAI (Stage 8) needs an `mcp` version below 2, and all stages share one
> environment. The newer protocol version `2026-07-28` has no `initialize` step and no sessions;
> Notebook 1 lists the changes. The ideas of this stage stay the same.

## Sample data

The servers use Brightleaf, the made-up company from the earlier stages: the employee handbook
from [Stage 2](../02-rag-fundamentals/data/handbook.md) and the canteen sales from
[Stage 6](../06-ai-agents/data/canteen_sales.csv). The servers live in [`servers/`](servers/).

## What the notebooks show

![Bar chart: three calls take about 1 second when each one starts a new stdio server, and about a hundredth of a second in one open session](assets/session_cost.png)

Notebook 2 measures what a connection costs. Over stdio, every new session starts a new program, so
three calls take about a second. In one open session, the same three calls take about a hundredth
of a second.

Notebook 3 attacks its own agent. A note with hidden instructions made the agent delete a file, and a
line in the system prompt did not stop it. Checks in code did: fewer tools, a person's approval, and
tool descriptions that cannot change without notice.

## Key terms

The notebook in brackets is where each term is explained in detail.

### MCP basics

| Term | Meaning |
| --- | --- |
| **MCP (Model Context Protocol)** | An open protocol that lets apps with a model use tools and data from other programs. (NB 1) |
| **Host** | The app with the model, such as an agent or a chat app. It runs one client per server. (NB 1) |
| **Client (MCP)** | The part of the host that holds the connection to one server. (NB 1) |
| **Server (MCP)** | A program that offers tools, resources, and prompts. (NB 1) |
| **Tool (MCP)** | A function that the model can call, with a description and a JSON schema for its arguments. (NB 1) |
| **Resource (MCP)** | Data that the app can read by a URI, such as `handbook://sections/vacation`. (NB 1) |
| **Resource template** | A resource URI with a placeholder, such as `handbook://sections/{slug}`. (NB 1) |
| **Prompt (MCP)** | A ready-made prompt with arguments, which a user can pick in an app. (NB 1) |
| **Transport** | How the messages travel: **stdio** (a subprocess) or **streamable HTTP** (a URL). (NB 1) |
| **JSON-RPC** | A format for requests and replies in JSON, with a method, parameters, and an id. MCP uses it. (NB 1) |
| **Notification** | A JSON-RPC message without an id. It gets no reply. (NB 1) |
| **Roots** | The folders or URLs that a client tells a server to work in. A hint, not a lock: the server must still check paths. Marked for removal in MCP `2026-07-28`. (NB 1) |
| **Sampling** | A server asks the client's model to write text. The host decides whether to allow it. Marked for removal in MCP `2026-07-28`. (NB 1) |
| **Elicitation** | A server asks the user for something it needs, such as a missing date. (NB 1) |
| **A2A (Agent2Agent)** | An open protocol that connects agents with other agents. MCP connects an agent with tools and data. (NB 1) |
| **FastMCP** | The part of the `mcp` package that turns Python functions into tools, resources, and prompts. (NB 1) |

### MCP and agents

| Term | Meaning |
| --- | --- |
| **Streamable HTTP** | A transport where the server runs on its own at a URL, and many clients can connect. (NB 2) |
| **langchain-mcp-adapters** | A library that turns MCP tools, resources, and prompts into LangChain objects. (NB 2) |
| **MultiServerMCPClient** | The adapter's client: it holds the connections to several servers. (NB 2) |
| **Session (MCP)** | One connection between a client and a server, from `initialize` to the end. Over stdio, a new session starts a new server process. MCP `2026-07-28` has no sessions. (NB 2) |
| **Tool name prefix** | The server's name in front of each tool name, so tools with the same name stay apart. (NB 2) |

### MCP security

| Term | Meaning |
| --- | --- |
| **Least privilege** | Give a program only the access it needs for its job, so a mistake or an attack can do less harm. (NB 3) |
| **Prompt injection** | Text that tries to give the model new instructions. Through a tool result, such as a note or a web page, it is **indirect** prompt injection. (NB 3) |
| **Tool poisoning** | A server hides instructions in a tool description, which the model reads before it picks a tool. (NB 3) |
| **Rug pull** | A server that changes its tool descriptions after you approved them. (NB 3) |
| **Pinning** | Keeping a fingerprint of each approved tool and refusing tools whose fingerprint changed. (NB 3) |
| **Approval (human in the loop)** | A pause before a tool runs, so a person can approve or reject the call with its arguments. (NB 3) |

### Project

| Term | Meaning |
| --- | --- |
| **Tool annotation** | A hint from the server about a tool, such as `readOnlyHint` for a tool that only reads. It comes from the server, so treat it as a claim, not a guarantee. (project) |

## Next

This is the last stage of the roadmap. The [roadmap overview](../README.md) lists every stage
and its projects.
