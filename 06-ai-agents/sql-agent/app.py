"""SQL agent: ask questions in plain English about Brightleaf's made-up company database.

Run it from the repo root:

    uv run python 06-ai-agents/sql-agent/app.py
"""

import os
from pathlib import Path

import gradio as gr
from sql_agent import Database, ask, build_agent, build_database

from roadmap import OLLAMA_ERRORS, explain_ollama_error

HERE = Path(__file__).parent
SCRIPT = HERE.parent / "data" / "brightleaf.sql"
SQL_TITLE = "🗄️ SQL used"
MAX_HISTORY = 6  # the last messages of the chat that go to the agent

database = Database(build_database(SCRIPT, HERE / ".cache" / "brightleaf.db"))
_agent = None


def get_agent():
    """The agent, created on first use (it needs Ollama)."""
    global _agent
    if _agent is None:
        _agent = build_agent(database)
    return _agent


def text_of(content) -> str:
    """Gradio sends message content either as a string or as a list of parts."""
    if isinstance(content, str):
        return content
    return " ".join(part.get("text", "") for part in content if isinstance(part, dict))


def chat_history(history: list[dict]) -> list[dict]:
    """The chat as plain messages for the agent, without the SQL boxes."""
    messages = [
        {"role": m["role"], "content": text_of(m["content"])}
        for m in history
        if (m.get("metadata") or {}).get("title") != SQL_TITLE
    ]
    return messages[-MAX_HISTORY:]


def sql_box(queries: list[str]) -> gr.ChatMessage:
    """A closed box under the answer with the queries the agent ran."""
    code = "\n\n".join(q.strip().rstrip(";") + ";" for q in queries)
    return gr.ChatMessage(
        role="assistant",
        content=f"```sql\n{code}\n```",
        metadata={"title": SQL_TITLE, "status": "done"},
    )


def respond(question: str, history: list[dict]):
    """Answer one question. Returns the chat and an empty input box."""
    question = question.strip()
    if not question:
        return history, ""
    history = [*history, {"role": "user", "content": question}]
    try:
        answer, queries = ask(get_agent(), question, chat_history(history[:-1]))
    except OLLAMA_ERRORS as error:
        return [*history, {"role": "assistant", "content": explain_ollama_error(error)}], ""
    replies: list = [{"role": "assistant", "content": answer}]
    if queries:
        replies.append(sql_box(queries))
    return [*history, *replies], ""


def tables_overview() -> str:
    """A short list of the tables and their row counts, for the page."""
    lines = [f"- **{name}**: {count} rows" for name, count in database.tables().items()]
    return "\n".join(lines)


def build_app() -> gr.Blocks:
    """Build the Gradio page and connect its events to the functions above."""
    with gr.Blocks(title="SQL agent") as app:
        gr.Markdown(
            "# SQL agent\n"
            "Ask about Brightleaf's teams, people, projects, and vacations in plain English. "
            "The agent writes SQL, runs it on a read-only database, and answers from the "
            "results. Open **🗄️ SQL used** under an answer to see its queries."
        )
        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(label="Chat", height=520)
                question = gr.Textbox(
                    placeholder="Ask about the company ...", show_label=False, submit_btn=True
                )
                gr.Examples(
                    examples=[
                        "Which team has the most active projects?",
                        "How many hours per week do all people on Brightleaf Go work on it?",
                        "Who has taken the most vacation days this year?",
                        "Which projects does Ken work on?",
                    ],
                    inputs=question,
                )
            with gr.Column(scale=1):
                gr.Markdown("#### The database\n" + tables_overview())
                gr.Markdown("The data is made up. The agent can only read it.")
        question.submit(respond, inputs=[question, chatbot], outputs=[chatbot, question])
    return app


if __name__ == "__main__":
    build_app().launch(server_name="127.0.0.1", server_port=int(os.getenv("PORT", "7868")))
