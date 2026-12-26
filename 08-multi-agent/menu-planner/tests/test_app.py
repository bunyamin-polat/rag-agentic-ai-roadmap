"""Tests for app.py: the plan on the page, and its error messages."""

import app
import ollama
import pandas as pd
import pytest
from menu_planner import Day, Menu, Plan, PlanError


def fake_plan(options) -> Plan:
    menu = Menu(days=[Day(day="Monday", main_dish="Vegetable lasagna", vegan_dish="Lentil soup")])
    return Plan(
        menu=menu,
        card=f"Welcome! Monday: Vegetable lasagna and Lentil soup ({options.fish_friday})",
        portions=pd.DataFrame({"Day": ["Monday"], "Portions": [39]}),
        shopping=pd.DataFrame({"Ingredient": ["spinach"], "Amount": ["1.6"], "Unit": ["kg"]}),
        seconds=14.2,
        calls=4,
        plan_checks=[["a main dish appears twice"], []],
    )


def test_make_plan_shows_the_card_the_tables_and_a_status(monkeypatch):
    monkeypatch.setattr(app, "plan_week", fake_plan)
    card, portions, shopping, status = app.make_plan(True, True)
    assert card.endswith("(True)")  # the options reach the planner
    assert portions["Portions"].tolist() == [39]
    assert shopping["Ingredient"].tolist() == ["spinach"]
    assert status == "✅ The plan passed the check on try 2. 4 model calls, 14 seconds."


def test_status_for_a_plan_that_passed_at_once():
    plan = fake_plan(app.Options())
    plan.plan_checks = [[]]
    assert app.status(plan).startswith("✅ The plan passed the first check.")


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (ConnectionError("Failed to connect"), "Cannot reach Ollama"),
        (ollama.ResponseError("model 'gpt-oss:20b' not found", 404), "ollama pull gpt-oss:20b"),
        (PlanError("Task failed guardrail validation"), "could not follow the rules in 3 tries"),
    ],
)
def test_make_plan_explains_errors(monkeypatch, error, message):
    def failing(options):
        raise error

    monkeypatch.setattr(app, "plan_week", failing)
    card, portions, shopping, status = app.make_plan(True, False)
    assert card == "" and portions.empty and shopping.empty
    assert message in status


def test_the_app_builds():
    assert app.build_app() is not None
