"""DocChat: ask questions about your documents; a LangGraph workflow checks, researches, verifies.

Run it from the repo root:

    uv run python 07-langgraph/docchat/app.py
"""

import hashlib
import os
from pathlib import Path

import gradio as gr
from docchat import Index, ask, build_graph, default_embed, load_chunks, model_steps

from roadmap import OLLAMA_ERRORS, explain_ollama_error

HERE = Path(__file__).parent
SAMPLES = [
    HERE.parents[1] / "02-rag-fundamentals" / "data" / "handbook.md",
    HERE.parents[1] / "02-rag-fundamentals" / "data" / "it_faq.html",
]
FILE_TYPES = [".pdf", ".md", ".txt", ".html"]
SOURCES_TITLE = "📄 Sources"
CHECK_TITLE = "🔎 Verification"
NO_DOCUMENTS = "⚠️ Load documents first, or use the Brightleaf documents."

graphs: dict[str, object] = {}  # one workflow per set of documents
_steps: dict | None = None


def steps() -> dict:
    """The model steps, created on first use (they need Ollama)."""
    global _steps
    if _steps is None:
        _steps = model_steps()
    return _steps


def load(paths: list[str] | None):
    """Read and index the files. Returns the key of the set (kept in the page) and a status."""
    if not paths:
        return None, ""
    try:
        digest = hashlib.sha256()
        for path in sorted(map(str, paths)):  # the key follows the content, not the file name
            digest.update(Path(path).read_bytes())
        key = digest.hexdigest()[:16]
        chunks = load_chunks(paths)
        if key not in graphs:
            graphs[key] = build_graph(Index(chunks, default_embed), steps())
    except OLLAMA_ERRORS as error:
        return None, explain_ollama_error(error)
    except (ValueError, OSError) as error:
        return None, f"⚠️ The documents could not be read: {error}"
    names = ", ".join(Path(p).name for p in paths)
    return key, f"{len(paths)} documents, {len(chunks)} chunks: {names}"


def load_samples():
    """Load the Brightleaf documents."""
    return load([str(p) for p in SAMPLES])


def sources_box(chunks) -> gr.ChatMessage:
    """A closed box with the start of each chunk that was used."""
    lines = [f"**[{i}]** {c.source}: {c.text[:120].strip()} ..." for i, c in enumerate(chunks, 1)]
    return gr.ChatMessage(
        role="assistant",
        content="\n\n".join(lines),
        metadata={"title": SOURCES_TITLE, "status": "done"},
    )


def check_box(state) -> gr.ChatMessage:
    """A closed box that says whether every statement is supported."""
    verdict = state["verdict"]
    attempts = state["attempts"]
    if verdict.supported:
        drafts = "in the first draft" if attempts == 1 else f"after {attempts} drafts"
        text = f"Every statement is supported by the sources, {drafts}."
    else:
        text = "Not every statement could be verified:\n\n" + "\n".join(
            f"- {p}" for p in verdict.problems
        )
    return gr.ChatMessage(
        role="assistant", content=text, metadata={"title": CHECK_TITLE, "status": "done"}
    )


def respond(question: str, history: list[dict], key: str | None):
    """Answer one question. Returns the chat and an empty input box."""
    question = question.strip()
    if not question:
        return history, ""
    history = [*history, {"role": "user", "content": question}]
    if key not in graphs:
        return [*history, {"role": "assistant", "content": NO_DOCUMENTS}], ""
    try:
        state = ask(graphs[key], question)
    except OLLAMA_ERRORS as error:
        return [*history, {"role": "assistant", "content": explain_ollama_error(error)}], ""
    replies: list = [{"role": "assistant", "content": state["answer"]}]
    if state.get("verdict") is not None:
        replies += [sources_box(state["chunks"]), check_box(state)]
    return [*history, *replies], ""


def build_app() -> gr.Blocks:
    """Build the Gradio page and connect its events to the functions above."""
    with gr.Blocks(title="DocChat") as app:
        gr.Markdown(
            "# DocChat\n"
            "Ask questions about your documents. A LangGraph workflow first checks whether the "
            "documents cover the question, then answers with citations, and then verifies the "
            "answer against the sources."
        )
        key = gr.State(None)
        with gr.Row():
            with gr.Column(scale=1):
                files = gr.File(label="Documents", file_count="multiple", file_types=FILE_TYPES)
                samples = gr.Button("Use the Brightleaf documents", size="sm")
                status = gr.Markdown()
            with gr.Column(scale=2):
                chatbot = gr.Chatbot(label="Chat", height=520)
                question = gr.Textbox(
                    placeholder="Ask about the documents ...", show_label=False, submit_btn=True
                )
                gr.Examples(
                    examples=[
                        "How long may I work from another country?",
                        "I am locked out after five wrong password tries. Whom do I call?",
                        "What was Brightleaf's revenue last year?",
                    ],
                    inputs=question,
                )
        files.upload(load, inputs=files, outputs=[key, status])
        samples.click(load_samples, outputs=[key, status])
        question.submit(respond, inputs=[question, chatbot, key], outputs=[chatbot, question])
    return app


if __name__ == "__main__":
    build_app().launch(server_name="127.0.0.1", server_port=int(os.getenv("PORT", "7870")))
