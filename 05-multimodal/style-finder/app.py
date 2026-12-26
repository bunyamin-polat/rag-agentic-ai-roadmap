"""Style finder: find clothes in a made-up shop catalog by photo, by words, or both.

Run it from the repo root:

    uv run python 05-multimodal/style-finder/app.py
"""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
from finder import ANY, Match, StyleFinder, read_photo

from roadmap import OLLAMA_ERRORS, explain_ollama_error

HERE = Path(__file__).parent
DATA = HERE.parent / "data"
PHOTOS = DATA / "images"
NO_INPUT = "⚠️ Add a photo, describe what you are looking for, or both."
NO_MATCH = "No product passes these filters. Try another category or a higher price."

finder = StyleFinder(DATA / "catalog", cache=HERE / ".cache")


def gallery(matches: list[Match]) -> list[tuple[str, str]]:
    """Gallery items: the product photo and a caption with the name and the price."""
    return [(str(m.product.image), f"{m.product.name} · ${m.product.price:g}") for m in matches]


# Gradio shows a progress bar for a handler whose argument defaults to gr.Progress().
def search(photo_path, wish, category, max_price, progress=gr.Progress()):  # noqa: B008
    """Find the products, then stream a recommendation. Yields the gallery and the answer."""
    wish = (wish or "").strip()
    if not photo_path and not wish:
        yield [], NO_INPUT
        return
    try:
        photo = read_photo(photo_path) if photo_path else None
        progress(0.1, desc="Searching the catalog ...")
        matches = finder.find(photo, wish, category, max_price)
        if not matches:
            yield [], NO_MATCH
            return
        items = gallery(matches)
        yield items, "*Writing a recommendation ...*"
        answer = ""
        for piece in finder.explain(matches, wish, photo, category):
            answer += piece
            yield items, answer
    except OSError:
        yield [], "⚠️ The photo could not be read. Try a JPEG or PNG file."
    except OLLAMA_ERRORS as error:
        yield [], explain_ollama_error(error)


def build_app() -> gr.Blocks:
    """Build the Gradio page and connect its events to the functions above."""
    categories = [ANY, *sorted({product.category for product in finder.products})]
    top_price = max(product.price for product in finder.products)
    with gr.Blocks(title="Style finder") as app:
        gr.Markdown(
            "# Style finder\n"
            "Find clothes in the shop's catalog by photo, by words, or both. "
            "The catalog is made up: 30 products, drawn by an image model."
        )
        with gr.Row():
            with gr.Column(scale=1):
                photo = gr.Image(label="Photo (optional)", type="filepath", height=280)
                wish = gr.Textbox(
                    label="What are you looking for? (optional)",
                    placeholder="a scarf in the same color, shoes for a wedding, ...",
                )
                with gr.Row():
                    category = gr.Dropdown(categories, value=ANY, label="Category")
                    max_price = gr.Slider(
                        10, top_price, value=top_price, step=5, label="Max price ($)"
                    )
                button = gr.Button("Find", variant="primary")
            with gr.Column(scale=2):
                matches = gr.Gallery(label="Matches", columns=4, height=230)
                answer = gr.Markdown()
        gr.Examples(
            examples=[
                [str(PHOTOS / "query_red_dress.jpg"), "", ANY, top_price],
                [str(PHOTOS / "query_red_dress.jpg"), "a scarf in the same color", ANY, top_price],
                [str(PHOTOS / "query_leather_jacket.jpg"), "", "trousers", top_price],
                [None, "shoes for a wedding", ANY, top_price],
                [None, "something warm for winter", ANY, 150],
            ],
            inputs=[photo, wish, category, max_price],
        )
        inputs = [photo, wish, category, max_price]
        button.click(search, inputs=inputs, outputs=[matches, answer])
        wish.submit(search, inputs=inputs, outputs=[matches, answer])
    return app


if __name__ == "__main__":
    build_app().launch(
        server_name="127.0.0.1",
        server_port=int(os.getenv("PORT", "7867")),
        allowed_paths=[str(DATA)],  # the catalog photos and the example photos
    )
