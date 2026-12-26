"""YouTube Q&A: load a video's transcript, read its summary, and chat about the video.

Run it from the repo root:

    uv run python 04-advanced-retrieval/youtube-qa/app.py
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence

import gradio as gr
from llama_index.core.llms import ChatMessage
from transcript import FILE_TYPES, Chunk, Transcript, TranscriptError, fetch_youtube, format_time
from transcript import load_file as load_transcript_file
from video_chat import VideoChat, with_links

from roadmap import OLLAMA_ERRORS, explain_ollama_error

SOURCES_TITLE = "🎬 Parts of the video used"
EMPTY_SUMMARY = "Load a video to see its summary."

assistant = VideoChat()


def video_info(video) -> str:
    """One line about the loaded video: where it comes from, its length, and its parts."""
    transcript = video.transcript
    source = f"[YouTube]({transcript.link(0)})" if transcript.youtube else "uploaded file"
    length = format_time(transcript.segments[-1].start) if transcript.has_times else "no times"
    return (
        f"### {transcript.title}\n"
        f"{source} · {length} · {transcript.language} · {len(video.chunks)} parts"
    )


def summary_step(step: int, steps: int) -> str:
    """The progress text for one step of the summary."""
    if steps == 1:
        return "Summarizing the transcript ..."
    if step < steps:
        return f"Summarizing part {step} of {steps - 1} ..."
    return "Combining the notes ..."


def load(read, progress):
    """Read a transcript with `read()`, index it, and summarize it.

    Returns the video id (kept in the session), the video info, the summary, and an empty chat.
    """
    try:
        progress(0.0, desc="Reading the transcript ...")
        transcript = read()
        progress(0.05, desc="Indexing the transcript ...")
        video = assistant.add(transcript)
        summary = assistant.summarize(
            video,
            progress=lambda step, steps: progress(
                step / (steps + 1), desc=summary_step(step, steps)
            ),
        )
    except TranscriptError as error:
        return None, f"⚠️ {error}", EMPTY_SUMMARY, []
    except OLLAMA_ERRORS as error:
        return None, explain_ollama_error(error), EMPTY_SUMMARY, []
    return transcript.video_id, video_info(video), with_links(summary, transcript), []


# Gradio shows a progress bar for a handler whose argument defaults to gr.Progress().
def load_link(url: str, progress=gr.Progress()):  # noqa: B008
    """Load a video from its YouTube link."""
    return load(lambda: fetch_youtube(url), progress)


def load_file(path: str | None, progress=gr.Progress()):  # noqa: B008
    """Load an uploaded transcript file."""
    if not path:
        return None, "", EMPTY_SUMMARY, []
    return load(lambda: load_transcript_file(path), progress)


def sources_markdown(chunks: Sequence[Chunk], transcript: Transcript, preview: int = 90) -> str:
    """One line per chunk used: its time (a link into the video on YouTube) and its first words."""
    lines = []
    for chunk in chunks:
        text = chunk.text if len(chunk.text) <= preview else chunk.text[:preview].rsplit(" ", 1)[0]
        text += " ..." if text != chunk.text else ""
        if chunk.start is None:
            lines.append(f"- {text}")
        elif transcript.youtube:
            lines.append(
                f"- **[{format_time(chunk.start)}]({transcript.link(chunk.start)})** {text}"
            )
        else:
            lines.append(f"- **{format_time(chunk.start)}** {text}")
    return "\n".join(lines)


def text_of(content) -> str:
    """Gradio sends message content either as a string or as a list of parts."""
    if isinstance(content, str):
        return content
    return " ".join(part.get("text", "") for part in content if isinstance(part, dict))


def to_llama(history: list[dict]) -> list[ChatMessage]:
    """Turn the Gradio chat into LlamaIndex messages: no source boxes, and links back to [03:12]."""
    return [
        ChatMessage(
            role=message["role"],
            content=re.sub(r"\[([\d:]+)\]\([^)]*\)", r"[\1]", text_of(message["content"])),
        )
        for message in history
        if (message.get("metadata") or {}).get("title") != SOURCES_TITLE
    ]


def respond(question: str, history: list[dict], video_id: str | None):
    """Stream the answer into the chat, then add the parts of the video it used."""
    question = question.strip()
    if not question:
        yield history, ""
        return
    history = [*history, {"role": "user", "content": question}]
    video = assistant.get(video_id) if video_id else None
    if video is None:
        yield [*history, {"role": "assistant", "content": "Load a video first."}], ""
        return

    try:
        chunks, stream = assistant.ask(video, question, to_llama(history[:-1]))
        answer = ""
        for piece in stream:
            if piece:
                answer += piece
                yield [*history, {"role": "assistant", "content": answer}], ""
    except OLLAMA_ERRORS as error:
        yield [*history, {"role": "assistant", "content": explain_ollama_error(error)}], ""
        return

    sources = gr.ChatMessage(
        role="assistant",
        content=sources_markdown(chunks, video.transcript),
        metadata={"title": SOURCES_TITLE, "status": "done"},
    )
    answer = with_links(answer.strip(), video.transcript)
    yield [*history, {"role": "assistant", "content": answer}, sources], ""


def build_app() -> gr.Blocks:
    """Build the Gradio page and connect its events to the functions above."""
    with gr.Blocks(title="YouTube Q&A") as app:
        gr.Markdown(
            "# YouTube Q&A\n"
            "Load a video's transcript to get a summary, then ask questions about the video. "
            "Answers link to the moments they come from."
        )
        video_id = gr.State(None)
        with gr.Row():
            with gr.Column(scale=1):
                with gr.Tab("YouTube link"):
                    url = gr.Textbox(
                        placeholder="https://www.youtube.com/watch?v=...",
                        show_label=False,
                        submit_btn="Load",
                    )
                with gr.Tab("Transcript file"):
                    upload = gr.File(label=", ".join(FILE_TYPES), file_types=list(FILE_TYPES))
                info = gr.Markdown()
                gr.Markdown("#### Summary")
                summary = gr.Markdown(EMPTY_SUMMARY)
            with gr.Column(scale=2):
                chatbot = gr.Chatbot(label="Chat", height=640)
                question = gr.Textbox(
                    placeholder="Ask about the video ...", show_label=False, submit_btn=True
                )
                gr.Examples(
                    examples=[
                        "What is the video about?",
                        "What are the main steps it explains?",
                        "Explain the last part in simple words.",
                    ],
                    inputs=question,
                )

        outputs = [video_id, info, summary, chatbot]
        url.submit(load_link, inputs=url, outputs=outputs)
        upload.upload(load_file, inputs=upload, outputs=outputs)
        question.submit(respond, inputs=[question, chatbot, video_id], outputs=[chatbot, question])
    return app


if __name__ == "__main__":
    build_app().launch(server_name="127.0.0.1", server_port=int(os.getenv("PORT", "7864")))
