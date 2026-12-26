"""Canteen menu planner: a crew plans a lunch week; code checks it and writes the shopping list.

Run it from the repo root:

    uv run python 08-multi-agent/menu-planner/app.py
"""

import os

import gradio as gr
import pandas as pd
from menu_planner import MAX_RETRIES, Options, PlanError, plan_week

from roadmap import OLLAMA_ERRORS, explain_ollama_error

PLAN_FAILED = (
    f"⚠️ The planner could not follow the rules in {MAX_RETRIES + 1} tries. Try again, or "
    "switch a rule off."
)


def status(plan) -> str:
    """One line about the run: time, model calls, and the checks of the plan."""
    tries = len(plan.plan_checks)
    checks = "passed the first check" if tries == 1 else f"passed the check on try {tries}"
    return f"✅ The plan {checks}. {plan.calls} model calls, {plan.seconds:.0f} seconds."


def make_plan(meat_free_monday: bool, fish_friday: bool):
    """Plan a week. Returns the menu card, the menu with portions, the shopping list, a status."""
    empty = pd.DataFrame()
    try:
        plan = plan_week(Options(meat_free_monday=meat_free_monday, fish_friday=fish_friday))
    except OLLAMA_ERRORS as error:
        return "", empty, empty, explain_ollama_error(error)
    except PlanError:
        return "", empty, empty, PLAN_FAILED
    return plan.card, plan.portions, plan.shopping, status(plan)


def build_app() -> gr.Blocks:
    """Build the Gradio page and connect its events to the functions above."""
    with gr.Blocks(title="Canteen menu planner") as app:
        gr.Markdown(
            "# Canteen menu planner\n"
            "A crew of three agents plans a lunch week for Brightleaf's canteen from its sales: "
            "an analyst reports the sales, a planner picks the dishes, and a writer makes the "
            "menu card. Code checks the plan and adds up the portions and the shopping list."
        )
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown(
                    "**Rules that always hold:** a main dish and a vegan dish every day, and no "
                    "main dish twice in the week."
                )
                meat_free_monday = gr.Checkbox(value=True, label="Meat-free Monday")
                fish_friday = gr.Checkbox(value=False, label="Fish on Friday")
                button = gr.Button("Plan the week", variant="primary")
                result = gr.Markdown()
            with gr.Column(scale=2):
                card = gr.Markdown(label="Menu card")
                portions = gr.Dataframe(
                    label="The menu and the expected portions", interactive=False
                )
                shopping = gr.Dataframe(label="Shopping list for the week", interactive=False)
        button.click(
            make_plan,
            inputs=[meat_free_monday, fish_friday],
            outputs=[card, portions, shopping, result],
        )
    return app


if __name__ == "__main__":
    build_app().launch(server_name="127.0.0.1", server_port=int(os.getenv("PORT", "7871")))
