"""Image Q&A: add an image and chat about it with a local vision model.

Run it from the repo root:

    uv run python 05-multimodal/image-qa/app.py
"""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
from image_chat import (
    ImageChat,
    ImageError,
    PreparedImage,
    Stats,
    Turn,
    latest_image,
    prepare_image,
    turns_from_chat,
)

from roadmap import OLLAMA_ERRORS, explain_ollama_error

IMAGES = Path(__file__).parent.parent / "data" / "images"
NO_IMAGE = "Add an image first: drag it into the box below, or pick an example."
EMPTY_BOX = {"text": "", "files": []}

assistant = ImageChat()


def chat_turns(history: list[dict]) -> list[Turn]:
    """The chat as turns for the model, without the app's own hints and error messages."""
    return [
        turn
        for turn in turns_from_chat(history)
        if not (turn.role == "assistant" and turn.text.startswith(("⚠️", NO_IMAGE)))
    ]


def status_line(model: str, stats: Stats, image: PreparedImage) -> str:
    """What the answer cost: the model, the time, the prompt tokens, and the image size."""
    size = f"image {image.width} x {image.height}"
    if image.original != (image.width, image.height):
        size += f", shrunk from {image.original[0]} x {image.original[1]}"
    return f"{model} · {stats.seconds:.1f} s · {stats.prompt_tokens:,} prompt tokens · {size}"


def reply(history: list[dict], text: str, status: str = ""):
    """The chat with an answer at the end, an empty input box, and a status line."""
    return [*history, {"role": "assistant", "content": text}], EMPTY_BOX, status


def respond(message: dict, history: list[dict]):
    """Add the image and the question to the chat, then stream the answer.

    Yields the chat, an empty input box, and a status line.
    """
    text = (message.get("text") or "").strip()
    files = message.get("files") or []
    if not text and not files:
        yield history, EMPTY_BOX, ""
        return
    history = [*history]
    history += [{"role": "user", "content": {"path": path}} for path in files]
    if text:
        history.append({"role": "user", "content": text})

    turns = chat_turns(history)
    path = latest_image(turns)
    if path is None:
        yield reply(history, NO_IMAGE)
        return
    try:
        image = prepare_image(path)
        stats, answer = Stats(), ""
        for piece in assistant.ask(turns, image.data, stats):
            answer += piece
            yield reply(history, answer)
    except ImageError as error:
        yield reply(history, f"⚠️ {error}")
        return
    except OLLAMA_ERRORS as error:
        yield reply(history, explain_ollama_error(error))
        return
    yield reply(history, answer.strip(), status_line(assistant.model, stats, image))


def build_app() -> gr.Blocks:
    """Build the Gradio page and connect its events to the functions above."""
    with gr.Blocks(title="Image Q&A") as app:
        gr.Markdown(
            "# Image Q&A\n"
            "Add an image and ask about it: a meal, a sign, a document, a chart, a product. "
            "Follow-up questions are about the newest image."
        )
        chatbot = gr.Chatbot(label="Chat", height=640)
        box = gr.MultimodalTextbox(
            placeholder="Add an image and ask about it ...",
            file_types=["image"],
            file_count="single",
            show_label=False,
            submit_btn=True,
        )
        status = gr.Markdown()
        gr.Examples(
            examples=[
                {
                    "text": "What is on this tray? Estimate the calories of each item.",
                    "files": [str(IMAGES / "canteen_lunch.jpg")],
                },
                {"text": "What does the sign say?", "files": [str(IMAGES / "canteen_sign.jpg")]},
                {
                    "text": "Describe this photo in two sentences.",
                    "files": [str(IMAGES / "query_raincoat.jpg")],
                },
            ],
            inputs=box,
        )
        box.submit(respond, inputs=[box, chatbot], outputs=[chatbot, box, status])
        chatbot.clear(lambda: "", outputs=status)  # the chat's trash button starts a new chat
    return app


if __name__ == "__main__":
    build_app().launch(
        server_name="127.0.0.1",
        server_port=int(os.getenv("PORT", "7866")),
        allowed_paths=[str(IMAGES)],  # the example images
    )
