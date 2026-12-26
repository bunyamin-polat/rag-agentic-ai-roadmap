"""Canteen menu planner: a CrewAI crew plans a lunch week, code checks it and adds up the shopping.

Three agents work in order. An analyst reports the sales, a planner picks the dishes for each
day, and a writer turns the plan into a short menu card. Guardrails check the plan and the card
in code. The expected portions and the shopping list come from code, never from the model.
"""

import os

# CrewAI sends usage data by default; turn that off before it is imported.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import ollama
import pandas as pd
from crewai import LLM, Agent, Crew, Process, Task
from crewai.events import LLMCallCompletedEvent, crewai_event_bus
from crewai.tools import tool
from pydantic import BaseModel

from roadmap import get_settings

logging.getLogger("crewai.llms.base_llm").setLevel(logging.ERROR)  # a warning on every call

HERE = Path(__file__).parent
SALES = HERE.parent.parent / "06-ai-agents" / "data" / "canteen_sales.csv"
RECIPES = HERE / "data" / "recipes.csv"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
MAX_RETRIES = 2  # a guardrail lets an agent try again this many times


# The next two classes are forms that a model fills. They have no docstrings, because
# Pydantic would send them to the model.
class Day(BaseModel):
    day: str
    main_dish: str
    vegan_dish: str


class Menu(BaseModel):
    days: list[Day]


@dataclass
class Options:
    """The rules the user can switch on. The other rules always hold."""

    meat_free_monday: bool = True
    fish_friday: bool = False


@dataclass
class Plan:
    """The finished week: the menu, its card, the portions, and the shopping list."""

    menu: Menu
    card: str
    portions: pd.DataFrame  # one row per day: the dishes and their expected portions
    shopping: pd.DataFrame  # Ingredient, Amount, Unit
    seconds: float = 0.0
    calls: int = 0
    plan_checks: list[list[str]] = field(default_factory=list)  # the problems found per try


class PlanError(Exception):
    """The crew could not make a plan that passes the checks."""


# --- Data -------------------------------------------------------------------------------------


def load_sales(path: Path = SALES) -> pd.DataFrame:
    """The canteen sales of Stage 6."""
    return pd.read_csv(path)


def load_recipes(path: Path = RECIPES) -> pd.DataFrame:
    """The made-up recipes: the ingredients for one portion of each dish."""
    return pd.read_csv(path)


def categories(sales: pd.DataFrame) -> dict[str, str]:
    """The category of each dish: vegan, vegetarian, meat, or fish."""
    return dict(sorted(zip(sales["dish"], sales["category"], strict=True)))


def sales_table(sales: pd.DataFrame) -> str:
    """Portions sold per dish, with category and price: what the analyst's tool returns."""
    table = sales.groupby(["dish", "category", "price"], as_index=False).agg(
        portions=("portions", "sum")
    )
    return table.sort_values("portions", ascending=False).to_string(index=False)


def expected_portions(sales: pd.DataFrame) -> dict[tuple[str, str], int]:
    """The average portions of each dish on each weekday, rounded up: a simple forecast."""
    means = sales.groupby(["dish", "weekday"])["portions"].mean()
    return {key: math.ceil(value) for key, value in means.items()}


# --- Rules and checks -------------------------------------------------------------------------


def rules(options: Options) -> str:
    """The house rules as a text for the planner."""
    text = (
        "Plan Monday to Friday. Each day has one main dish and one vegan dish. The main dish "
        "must be a meat, fish, or vegetarian dish, never a vegan one. The vegan dish must be a "
        "vegan dish. No main dish may appear twice in the week. Use only dishes from the report."
    )
    if options.meat_free_monday:
        text += " On Monday, the main dish must be vegetarian."
    if options.fish_friday:
        text += " On Friday, the main dish must be fish."
    return text


def problems(menu: Menu, category: dict[str, str], options: Options) -> list[str]:
    """Every rule that the menu breaks. An empty list means the menu is fine."""
    found = []
    if [d.day for d in menu.days] != DAYS:
        found.append("the days are not Monday to Friday, in order")
    for d in menu.days:
        if category.get(d.main_dish) in (None, "vegan"):
            found.append(f"{d.day}: the main dish {d.main_dish!r} is vegan or unknown")
        if category.get(d.vegan_dish) != "vegan":
            found.append(f"{d.day}: {d.vegan_dish!r} is not a vegan dish")
    mains = [d.main_dish for d in menu.days]
    if len(set(mains)) < len(mains):
        found.append("a main dish appears twice")
    main_kind = {d.day: category.get(d.main_dish) for d in menu.days}
    if options.meat_free_monday and main_kind.get("Monday") != "vegetarian":
        found.append("Monday: the main dish is not vegetarian")
    if options.fish_friday and main_kind.get("Friday") != "fish":
        found.append("Friday: the main dish is not fish")
    return found


def feedback(found: list[str], category: dict[str, str], options: Options) -> str:
    """What the planner gets on a retry. A retry loses the report, so name the dishes here."""
    mains = ", ".join(f"{dish} ({kind})" for dish, kind in category.items() if kind != "vegan")
    vegan = ", ".join(dish for dish, kind in category.items() if kind == "vegan")
    return (
        f"Fix these problems: {'; '.join(found)}. The rules: {rules(options)} "
        f"Main dishes: {mains}. Vegan dishes: {vegan}."
    )


def card_problems(card: str, menu: Menu) -> list[str]:
    """The days and dishes of the menu that the card does not mention."""
    text = card.lower()
    names = DAYS + [name for d in menu.days for name in (d.main_dish, d.vegan_dish)]
    return [f"{name} is missing" for name in dict.fromkeys(names) if name.lower() not in text]


def menu_lines(menu: Menu) -> str:
    """The menu as one line per day."""
    return "\n".join(f"{d.day}: {d.main_dish} and {d.vegan_dish}" for d in menu.days)


# --- The shopping list ------------------------------------------------------------------------


def portions_table(menu: Menu, portions: dict[tuple[str, str], int]) -> pd.DataFrame:
    """The dishes of each day with their expected portions."""
    rows = [
        {
            "Day": d.day,
            "Main dish": d.main_dish,
            "Portions": portions.get((d.main_dish, d.day), 0),
            "Vegan dish": d.vegan_dish,
            "Vegan portions": portions.get((d.vegan_dish, d.day), 0),
        }
        for d in menu.days
    ]
    return pd.DataFrame(rows)


def shopping_list(table: pd.DataFrame, recipes: pd.DataFrame) -> pd.DataFrame:
    """Add up the ingredients for the planned portions. Grams become kg, ml become liters."""
    planned = pd.concat(
        [
            table[["Main dish", "Portions"]].set_axis(["dish", "portions"], axis=1),
            table[["Vegan dish", "Vegan portions"]].set_axis(["dish", "portions"], axis=1),
        ]
    )
    planned = planned.groupby("dish", as_index=False).agg(portions=("portions", "sum"))
    needed = recipes.merge(planned, on="dish")
    needed["total"] = needed["amount"] * needed["portions"]
    totals = needed.groupby(["ingredient", "unit"], as_index=False).agg(total=("total", "sum"))

    rows = []
    for ingredient, unit, total in totals.itertuples(index=False):
        if unit in ("g", "ml"):  # round up to 0.1 kg or 0.1 l
            amount, unit = f"{math.ceil(total / 100) / 10:g}", "kg" if unit == "g" else "l"
        else:
            amount, unit = str(math.ceil(total)), "pieces" if unit == "piece" else unit
        rows.append({"Ingredient": ingredient, "Amount": amount, "Unit": unit})
    return pd.DataFrame(rows)


# --- The crew ---------------------------------------------------------------------------------


def make_llm() -> LLM:
    """The CrewAI model for the Ollama server, with short thinking."""
    settings = get_settings()
    model = settings.chat_model
    return LLM(
        model=f"ollama/{model}",
        base_url=settings.ollama_host,
        temperature=0,
        reasoning_effort="low" if model.startswith("gpt-oss") else None,
    )


def build_crew(options: Options, llm: LLM, sales: pd.DataFrame, checks: list[list[str]]) -> Crew:
    """The analyst, the planner, and the writer, with a guardrail on the plan and the card."""
    category = categories(sales)

    @tool("Dish sales")
    def dish_sales() -> str:
        """Portions sold per dish from January to June, with the category and the price."""
        return sales_table(sales)

    def check_plan(output):
        found = problems(output.pydantic, category, options)
        checks.append(found)
        return (False, feedback(found, category, options)) if found else (True, output)

    def check_card(output):
        menu = plan.output.pydantic
        missing = card_problems(output.raw, menu)
        if missing:
            return False, f"Mention every day and dish of this menu:\n{menu_lines(menu)}"
        return True, output

    analyst = Agent(
        role="Canteen data analyst",
        goal="Find out which dishes sell how well at Brightleaf's canteen",
        backstory="You read sales numbers carefully and report only what the data says.",
        tools=[dish_sales],
        llm=llm,
    )
    planner = Agent(
        role="Menu planner",
        goal="Plan a varied lunch week that Brightleaf's employees will buy",
        backstory="You plan the menus of an office canteen and follow the house rules exactly.",
        llm=llm,
    )
    writer = Agent(
        role="Menu card writer",
        goal="Write a short, friendly menu card for the canteen's notice board",
        backstory="You write clear, warm texts for an office canteen. You never add facts.",
        llm=llm,
    )
    report = Task(
        description="Report every dish with its category, its price, and the portions sold.",
        expected_output="A list of all dishes: name, category, price, portions.",
        agent=analyst,
    )
    plan = Task(
        description=rules(options),
        expected_output="The menu for Monday to Friday.",
        agent=planner,
        context=[report],
        output_pydantic=Menu,
        guardrail=check_plan,
        guardrail_max_retries=MAX_RETRIES,
    )
    card = Task(
        description=(
            "Write the menu card for the week: one short line per day, Monday to Friday, with "
            "the day, the main dish, and the vegan dish, using the dish names exactly. Add one "
            "short welcome sentence at the top. Do not add prices, ingredients, or other dishes."
        ),
        expected_output="A short menu card in Markdown: a welcome sentence and five lines.",
        agent=writer,
        context=[plan],
        guardrail=check_card,
        guardrail_max_retries=MAX_RETRIES,
    )
    return Crew(
        agents=[analyst, planner, writer],
        tasks=[report, plan, card],
        process=Process.sequential,
    )


_calls: list[object] = []
_run_lock = threading.Lock()  # one plan at a time: the call count is shared


@crewai_event_bus.on(LLMCallCompletedEvent)
def _count_call(source, event):
    _calls.append(event)


def run_crew(crew: Crew) -> int:
    """Run the crew. Returns the number of model calls it made."""
    with _run_lock:
        _calls.clear()
        try:
            crew.kickoff()
        except ValueError as error:
            if "not found" in str(error):  # a missing model: report it like Ollama does
                raise ollama.ResponseError(str(error), 404) from error
            raise
        except Exception as error:
            if "guardrail" in str(error):
                raise PlanError(str(error)) from error
            raise
        crewai_event_bus.flush()
        return len(_calls)


def plan_week(options: Options, llm: LLM | None = None) -> Plan:
    """Plan a week with the crew, then add up the portions and the shopping list in code."""
    sales = load_sales()
    checks: list[list[str]] = []
    crew = build_crew(options, llm or make_llm(), sales, checks)
    start = time.perf_counter()
    calls = run_crew(crew)
    seconds = time.perf_counter() - start
    menu = crew.tasks[1].output.pydantic
    table = portions_table(menu, expected_portions(sales))
    return Plan(
        menu=menu,
        card=crew.tasks[2].output.raw,
        portions=table,
        shopping=shopping_list(table, load_recipes()),
        seconds=seconds,
        calls=calls,
        plan_checks=checks,
    )
