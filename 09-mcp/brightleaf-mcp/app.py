"""Brightleaf assistant: chat with an agent that uses two MCP servers and asks before it writes.

Run it from the repo root:

    uv run python 09-mcp/brightleaf-mcp/app.py
"""

import json
import os
import uuid

import assistant
import gradio as gr

from roadmap import OLLAMA_ERRORS, explain_ollama_error

SERVER_OF = {
    "search_handbook": "brightleaf",
    "read_section": "brightleaf",
    "dish_sales": "brightleaf",
    "monthly_portions": "brightleaf",
    "expected_portions": "brightleaf",
}
_session: dict = {}  # the tools and the agent, loaded on first use (the servers start then)


async def session() -> dict:
    """The agent and its tools, built once for the whole app."""
    if not _session:
        box = await assistant.load_tools()
        _session.update(box=box, agent=assistant.build_agent(box.tools))
    return _session


def tools_panel(box) -> str:
    """Which tools the agent may use, and which were refused."""
    lines = ["**Tools in use**"]
    for tool in box.tools:
        server = SERVER_OF.get(tool.name, "notes")
        mark = " — asks you first" if tool.name in assistant.NEEDS_APPROVAL else ""
        lines.append(f"- `{tool.name}` ({server}){mark}")
    if box.refused:
        lines.append("\n**Refused tools**")
        lines += [f"- ⛔ `{name}`: {reason}" for name, reason in box.refused]
    return "\n".join(lines)


def turn_messages(turn) -> list[gr.ChatMessage]:
    """Each tool call as a closed box, then the answer."""
    messages = [
        gr.ChatMessage(
            role="assistant",
            content=result[:600],
            metadata={"title": f"🔧 {name} {json.dumps(args)}", "status": "done"},
        )
        for name, args, result in turn.tool_calls
    ]
    if turn.answer:
        messages.append(gr.ChatMessage(role="assistant", content=turn.answer))
    return messages


def approval_text(turn) -> str:
    """The tool calls that wait, with all their arguments, as Markdown."""
    lines = ["**⏸️ The assistant waits for your approval**"]
    for request in turn.pending:
        lines.append(f"- `{request['name']}` with {json.dumps(request['args'])}")
    return "\n".join(lines)


def after(history: list, turn):
    """The outputs after a turn: the chat, the text box, and the approval panel."""
    history = history + turn_messages(turn)
    waiting = bool(turn.pending)
    return (
        history,
        gr.update(value="", interactive=not waiting),
        gr.update(visible=waiting),
        approval_text(turn) if waiting else "",
    )


def error(history: list, text: str):
    """The chat with an error message, and the approval panel hidden."""
    history = [*history, gr.ChatMessage(role="assistant", content=text)]
    return history, gr.update(interactive=True), gr.update(visible=False), ""


async def respond(message: str, history: list, thread: str):
    """Send a message to the agent, then show its answer or the approval panel."""
    message = message.strip()
    if not message:
        return history, gr.update(), gr.update(), gr.update()
    history = [*history, gr.ChatMessage(role="user", content=message)]
    try:
        turn = await assistant.ask((await session())["agent"], thread, message)
    except OLLAMA_ERRORS as problem:
        return error(history, explain_ollama_error(problem))
    return after(history, turn)


async def decide(approve: bool, history: list, thread: str):
    """Tell the agent the user's decision, and show how it goes on."""
    note = "✅ Approved." if approve else "❌ Rejected."
    history = [*history, gr.ChatMessage(role="user", content=note)]
    try:
        turn = await assistant.decide((await session())["agent"], thread, approve)
    except OLLAMA_ERRORS as problem:
        return error(history, explain_ollama_error(problem))
    return after(history, turn)


async def approve(history: list, thread: str):
    """The Approve button."""
    return await decide(True, history, thread)


async def reject(history: list, thread: str):
    """The Reject button."""
    return await decide(False, history, thread)


async def start():
    """A new conversation for each page, and the tools panel."""
    return str(uuid.uuid4()), tools_panel((await session())["box"])


def build_app() -> gr.Blocks:
    """Build the Gradio page and connect its events to the functions above."""
    with gr.Blocks(title="Brightleaf assistant") as app:
        gr.Markdown(
            "# Brightleaf assistant\n"
            "An agent with the tools of two MCP servers: the Brightleaf server (handbook and "
            "canteen) and a notes server. It uses only tools whose descriptions you approved, "
            "and it asks you before it writes or deletes a note."
        )
        thread = gr.State("")
        with gr.Row():
            with gr.Column(scale=3):
                chat = gr.Chatbot(height=460, label="Chat")
                box = gr.Textbox(placeholder="Ask about Brightleaf...", show_label=False)
                with gr.Group(visible=False) as waiting:
                    request = gr.Markdown()
                    with gr.Row():
                        yes = gr.Button("Approve", variant="primary")
                        no = gr.Button("Reject", variant="stop")
                gr.Examples(
                    examples=[
                        "How many vacation days can I carry over?",
                        "Which vegan dish sold best, and how many portions should we cook on "
                        "Friday?",
                        "Write a note called lunch.txt: Friday, Salmon with rice and Lentil soup.",
                        "Delete the note lunch.txt.",
                    ],
                    inputs=box,
                )
            with gr.Column(scale=1):
                tools = gr.Markdown()
        outputs = [chat, box, waiting, request]
        box.submit(respond, inputs=[box, chat, thread], outputs=outputs)
        yes.click(approve, inputs=[chat, thread], outputs=outputs)
        no.click(reject, inputs=[chat, thread], outputs=outputs)
        app.load(start, outputs=[thread, tools])
    return app


if __name__ == "__main__":
    build_app().launch(server_name="127.0.0.1", server_port=int(os.getenv("PORT", "7872")))
