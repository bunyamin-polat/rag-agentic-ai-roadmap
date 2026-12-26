"""Chart agent: ask in plain English for a chart of a CSV file.

Run it from the repo root:

    uv run python 06-ai-agents/chart-agent/app.py
"""

import hashlib
import os
from pathlib import Path

import gradio as gr
import pandas as pd
from chart_agent import ChartError, ChartSession, ask, build_agent, describe, load_table

from roadmap import OLLAMA_ERRORS, explain_ollama_error

HERE = Path(__file__).parent
SAMPLE = HERE.parent / "data" / "canteen_sales.csv"
NO_DATA = "⚠️ Load a CSV file first, or use the sample data."

sessions: dict[str, dict] = {}  # one table, its tools, and its agent per file


def load(path: str | None):
    """Read a CSV file. Returns its key (kept in the page state) and a description."""
    if not path:
        return None, ""
    try:
        table = load_table(path)
    except (ChartError, ValueError, UnicodeDecodeError, pd.errors.ParserError) as error:
        return None, f"⚠️ The file could not be read: {error}"
    key = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
    sessions.setdefault(key, {"session": ChartSession(table), "agent": None})
    return key, f"**{Path(path).name}**\n\n" + describe(table)


def load_sample():
    """Load the canteen sales."""
    return load(str(SAMPLE))


def make(request: str, key: str | None):
    """Run one request. Returns the chart file, its numbers, and the agent's text."""
    request = request.strip()
    if not request:
        return None, None, ""
    if key not in sessions:
        return None, None, NO_DATA
    entry = sessions[key]
    try:
        if entry["agent"] is None:
            entry["agent"] = build_agent(entry["session"])
        text, chart = ask(entry["agent"], entry["session"], request)
    except OLLAMA_ERRORS as error:
        return None, None, explain_ollama_error(error)
    if chart is None:
        return None, None, text or "No chart was drawn."
    numbers = chart.numbers.round(2).reset_index()
    numbers.columns = [chart.numbers.index.name or "group", "value"]
    return str(chart.path), numbers, text


def build_app() -> gr.Blocks:
    """Build the Gradio page and connect its events to the functions above."""
    with gr.Blocks(title="Chart agent") as app:
        gr.Markdown(
            "# Chart agent\n"
            "Load a table and ask for a chart in plain English. The agent picks the chart, the "
            "columns, and a filter; fixed code does the grouping and the drawing."
        )
        key = gr.State(None)
        with gr.Row():
            with gr.Column(scale=1):
                upload = gr.File(label="CSV file", file_types=[".csv"])
                sample = gr.Button("Use the sample data", size="sm")
                columns = gr.Markdown()
            with gr.Column(scale=2):
                request = gr.Textbox(
                    placeholder="Which chart would you like?", show_label=False, submit_btn=True
                )
                gr.Examples(
                    examples=[
                        "Show the total portions per dish as a bar chart.",
                        "How did the portions of lentil soup change from month to month?",
                        "Show the share of each category in all portions as a pie chart.",
                        "What are the average portions of the salmon per weekday?",
                    ],
                    inputs=request,
                )
                chart = gr.Image(label="Chart", type="filepath", height=360)
                answer = gr.Markdown()
                numbers = gr.Dataframe(label="The numbers", interactive=False)
        upload.upload(load, inputs=upload, outputs=[key, columns])
        sample.click(load_sample, outputs=[key, columns])
        request.submit(make, inputs=[request, key], outputs=[chart, numbers, answer])
    return app


if __name__ == "__main__":
    build_app().launch(server_name="127.0.0.1", server_port=int(os.getenv("PORT", "7869")))
