"""Tests for menu_planner.py: the rules, the checks, the shopping list, and the crew."""

from types import SimpleNamespace

import ollama
import pandas as pd
import pytest
from crewai import LLM
from menu_planner import (
    DAYS,
    Day,
    Menu,
    Options,
    PlanError,
    build_crew,
    card_problems,
    categories,
    expected_portions,
    feedback,
    load_recipes,
    load_sales,
    portions_table,
    problems,
    rules,
    run_crew,
    shopping_list,
)

MAINS = ["Vegetable lasagna", "Chicken wrap", "Beef burger", "Mushroom risotto", "Salmon with rice"]
VEGAN = ["Chickpea curry", "Lentil soup", "Falafel bowl", "Chickpea curry", "Falafel bowl"]
GOOD = Menu(
    days=[
        Day(day=day, main_dish=main, vegan_dish=vegan)
        for day, main, vegan in zip(DAYS, MAINS, VEGAN, strict=True)
    ]
)


def changed(menu: Menu, index: int, **fields) -> Menu:
    menu = menu.model_copy(deep=True)
    for name, value in fields.items():
        setattr(menu.days[index], name, value)
    return menu


@pytest.fixture(scope="module")
def category():
    return categories(load_sales())


def test_rules_add_the_chosen_options():
    text = rules(Options(meat_free_monday=False, fish_friday=True))
    assert "No main dish may appear twice" in text
    assert "Friday, the main dish must be fish" in text
    assert "Monday" not in text.split("Plan Monday to Friday.")[1]


def test_a_good_menu_has_no_problems(category):
    assert problems(GOOD, category, Options(meat_free_monday=True, fish_friday=True)) == []


@pytest.mark.parametrize(
    ("menu", "expected"),
    [
        (changed(GOOD, 4, main_dish="Chicken wrap"), "a main dish appears twice"),
        (changed(GOOD, 1, main_dish="Lentil soup"), "Tuesday: the main dish 'Lentil soup'"),
        (changed(GOOD, 2, vegan_dish="Beef burger"), "Wednesday: 'Beef burger' is not a vegan"),
        (changed(GOOD, 3, main_dish="Pizza"), "Thursday: the main dish 'Pizza' is vegan or"),
        (changed(GOOD, 0, main_dish="Beef burger"), "Monday: the main dish is not vegetarian"),
        (changed(GOOD, 4, main_dish="Beef burger"), "Friday: the main dish is not fish"),
        (changed(GOOD, 0, day="Sunday"), "the days are not Monday to Friday"),
    ],
)
def test_problems_find_each_broken_rule(category, menu, expected):
    found = problems(menu, category, Options(meat_free_monday=True, fish_friday=True))
    assert any(expected in problem for problem in found), found


def test_options_that_are_off_are_not_checked(category):
    menu = changed(GOOD, 0, main_dish="Beef burger")
    menu = changed(menu, 2, main_dish="Vegetable lasagna")
    assert problems(menu, category, Options(meat_free_monday=False)) == []


def test_feedback_names_the_rules_and_the_dishes(category):
    text = feedback(["a main dish appears twice"], category, Options(fish_friday=True))
    assert text.startswith("Fix these problems: a main dish appears twice.")
    assert "Salmon with rice (fish)" in text
    assert "Vegan dishes: Chickpea curry, Falafel bowl, Lentil soup." in text
    assert "On Friday, the main dish must be fish." in text


def test_card_problems_list_missing_days_and_dishes():
    card = "\n".join(f"{d.day}: {d.main_dish} and {d.vegan_dish}" for d in GOOD.days)
    assert card_problems(card, GOOD) == []
    assert card_problems(card.replace("Beef burger", "Burger"), GOOD) == ["Beef burger is missing"]


def test_expected_portions_are_weekday_averages_rounded_up():
    sales = pd.DataFrame(
        {
            "dish": ["Soup", "Soup", "Soup"],
            "weekday": ["Monday", "Monday", "Tuesday"],
            "portions": [10, 11, 7],
        }
    )
    assert expected_portions(sales) == {("Soup", "Monday"): 11, ("Soup", "Tuesday"): 7}


def test_shopping_list_adds_up_and_converts_units():
    menu = Menu(
        days=[
            Day(day="Monday", main_dish="Salmon with rice", vegan_dish="Chickpea curry"),
            Day(day="Tuesday", main_dish="Beef burger", vegan_dish="Chickpea curry"),
        ]
    )
    portions = {
        ("Salmon with rice", "Monday"): 10,
        ("Chickpea curry", "Monday"): 20,
        ("Beef burger", "Tuesday"): 5,
        ("Chickpea curry", "Tuesday"): 1,
    }
    table = portions_table(menu, portions)
    assert table["Portions"].tolist() == [10, 5]
    assert table["Vegan portions"].tolist() == [20, 1]

    shopping = shopping_list(table, load_recipes()).set_index("Ingredient")
    # rice: 10 x 90 g (salmon) + 21 x 80 g (curry) = 2580 g -> 2.6 kg (rounded up)
    assert shopping.loc["rice"].tolist() == ["2.6", "kg"]
    assert shopping.loc["coconut milk"].tolist() == ["2.1", "l"]  # 21 x 100 ml
    assert shopping.loc["beef patties"].tolist() == ["5", "pieces"]
    assert "mozzarella" not in shopping.index  # no lasagna this week


def test_other_units_keep_their_name():
    table = pd.DataFrame(
        {"Main dish": ["Soup"], "Portions": [3], "Vegan dish": ["Salad"], "Vegan portions": [0]}
    )
    recipes = pd.DataFrame(
        {"dish": ["Soup"], "ingredient": ["tomatoes"], "amount": [0.5], "unit": ["can"]}
    )
    assert shopping_list(table, recipes).to_dict("records") == [
        {"Ingredient": "tomatoes", "Amount": "2", "Unit": "can"}
    ]


def test_the_crew_has_three_tasks_in_order():
    checks: list[list[str]] = []
    crew = build_crew(Options(), LLM(model="ollama/gpt-oss:20b"), load_sales(), checks)
    report, plan, card = crew.tasks
    roles = ["Canteen data analyst", "Menu planner", "Menu card writer"]
    assert [a.role for a in crew.agents] == roles
    assert plan.context == [report] and card.context == [plan]
    assert plan.output_pydantic is Menu
    assert [t.name for t in crew.agents[0].tools] == ["Dish sales"]


def test_the_plan_guardrail_sends_feedback_and_counts_checks():
    checks: list[list[str]] = []
    crew = build_crew(Options(), LLM(model="ollama/gpt-oss:20b"), load_sales(), checks)
    guardrail = crew.tasks[1].guardrail

    ok, result = guardrail(SimpleNamespace(pydantic=changed(GOOD, 4, main_dish="Chicken wrap")))
    assert not ok and result.startswith("Fix these problems: a main dish appears twice")
    output = SimpleNamespace(pydantic=GOOD)
    assert guardrail(output) == (True, output)
    assert checks == [["a main dish appears twice"], []]


class FakeCrew:
    def __init__(self, error: Exception):
        self.error = error

    def kickoff(self):
        raise self.error


def test_run_crew_turns_errors_into_clear_ones():
    missing = ValueError("Model x:1b not found: Error code: 404 - model 'x:1b' not found")
    with pytest.raises(ollama.ResponseError) as raised:
        run_crew(FakeCrew(missing))
    assert raised.value.status_code == 404

    with pytest.raises(PlanError):
        run_crew(FakeCrew(Exception("Task failed guardrail validation after 2 retries.")))

    with pytest.raises(ConnectionError):
        run_crew(FakeCrew(ConnectionError("Failed to connect")))
