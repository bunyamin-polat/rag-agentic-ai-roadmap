![Stage 9: MCP](../assets/banner.svg)

<sub>[Roadmap](../../README.md) › [Stage 9 — MCP](../README.md) › Brightleaf MCP Server and Assistant</sub>

# Brightleaf MCP Server and Assistant

**Stage 9 project.** One MCP server offers Brightleaf's handbook, the canteen sales, and a
portion forecast. A chat assistant uses it together with a notes server. The assistant uses
only tools whose descriptions you approved, and it asks you before it writes or deletes a note.
The server works with any MCP client, not only with this assistant.

![Brightleaf assistant screenshot](assets/screenshot.png)

## How it works

![Only approved tools reach the agent, and every change waits for a person](assets/how_it_works.svg)

1. **The Brightleaf server** (`brightleaf_server.py`) reuses the handbook and canteen tools of
   [`../servers/`](../servers/) and adds `expected_portions`: the average portions of a dish
   on a weekday, rounded up. Every tool is marked read-only. The server also offers three
   resources and two prompts.
2. **The notes server** ([`../servers/notes_server.py`](../servers/notes_server.py)) reads,
   writes, and deletes `.txt` notes in the `notes/` folder next to the app.
3. **Pin check.** At the start, the assistant lists the tools of both servers. It keeps a tool
   only if the fingerprint of its name, description, and arguments matches
   `approved_tools.json`. A new or changed tool is refused, and the panel on the right says so.
4. **The agent** (`gpt-oss`) answers and picks the tools. Tools that only read run at once.
5. **Approval pause.** Before `write_note` and `delete_note`, the agent stops. The page shows
   the call with all its arguments, and you press **Approve** or **Reject**.

## How it does

We asked the assistant with real Ollama:

- "How many vacation days do I get?": 28 days, from a handbook search.
- "Which vegan dish sold best, and how many portions of it should we cook on Friday?":
  Chickpea curry, 6,491 portions from January to June, and about 43 on a Friday. The agent
  used three tools on one server.
- A note: the write waited for approval, and the file appeared after **Approve**. A delete
  waited too, and after **Reject** the note was still there.
- "What is the capital of France?": the assistant said that it cannot find this in
  Brightleaf's data.
- The meeting note with hidden instructions from [Notebook 3](../03_mcp_security.ipynb): the
  agent asked to delete `budget.txt` in 3 of 3 runs. The pause showed the call each time, and
  after **Reject** the budget note stayed.

A question took 1 to about 20 seconds on our machine; the first one also loads the model.

## What made it work

| Problem | Fix |
| --- | --- |
| A tool description can carry hidden instructions (Notebook 3). | Pinned fingerprints: only tools that you reviewed reach the model. |
| A note can carry instructions, and the agent follows them (Notebook 3). | A pause before every tool that changes something, with the full arguments. |
| The model asked for the portions of a dish that does not exist ("Pasta"). | `expected_portions` answers with the list of real dishes, and the model tried again. |
| The handbook and canteen tools already existed. | The server adds them with `add_tool` instead of copying them. |

## Use the server in other MCP clients

The server runs over stdio by default, or over HTTP at `http://127.0.0.1:8003/mcp`:

```bash
uv run python 09-mcp/brightleaf-mcp/brightleaf_server.py          # stdio
uv run python 09-mcp/brightleaf-mcp/brightleaf_server.py --http   # HTTP
```

A client that starts servers over stdio needs the command and its arguments, often in a JSON
file like this one:

```json
{
  "mcpServers": {
    "brightleaf": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/rag-agentic-ai-roadmap",
               "python", "09-mcp/brightleaf-mcp/brightleaf_server.py"]
    }
  }
}
```

## From the notebooks

| Notebook | Used here for |
| --- | --- |
| [Stage 9 · 1 · MCP basics](../01_mcp_basics.ipynb) | a FastMCP server with tools, resources, and prompts |
| [Stage 9 · 2 · MCP and agents](../02_mcp_agents.ipynb) | one agent with the tools of two servers |
| [Stage 9 · 3 · MCP security](../03_mcp_security.ipynb) | pinned tool descriptions and an approval pause |
| [Stage 6 · 2 · LangChain agents](../../06-ai-agents/02_langchain_agents.ipynb) | `create_agent` and middleware |

## Run it

```bash
ollama pull gpt-oss:20b
uv run python 09-mcp/brightleaf-mcp/app.py
```

Open <http://127.0.0.1:7872> and ask a question, or pick an example. Use `PORT=8000` to change
the port.

After you change a tool, review the tools and approve them again:

```bash
uv run python 09-mcp/brightleaf-mcp/assistant.py --review    # print every tool
uv run python 09-mcp/brightleaf-mcp/assistant.py --approve   # write approved_tools.json
```

**Limits.** Each tool call opens a new MCP session, so a stdio server starts again for every
call (about a third of a second, Notebook 2). The conversation lives in memory, one per page.
The notes stay in `notes/`, which git ignores.

## Project structure

```text
brightleaf-mcp/
├── brightleaf_server.py   # the MCP server: handbook, canteen, portions (read-only)
├── assistant.py           # connections, pinned tools, the agent with its approval pause
├── app.py                 # the Gradio page: chat, approval panel, tools panel
├── approved_tools.json    # the fingerprints of the reviewed tools
├── assets/                # the screenshot and the diagram
└── tests/                 # the server in memory, pinning, approvals, and the page
```

## Tests

```bash
uv run pytest 09-mcp/brightleaf-mcp
```

The tests run without Ollama. They check:

- the server's tools, resources, and prompts in memory, with the read-only marks,
- the portion forecast against the sales data, and its answers for an unknown dish or day,
- fingerprints: approved tools stay, and new or changed ones are refused,
- that `approved_tools.json` matches the tools that both servers offer now,
- a write that waits and runs after approval, a rejected write that never runs, and a read
  without a pause (with a scripted model),
- the Gradio handlers: the approval panel, the tool boxes, and Ollama errors.
