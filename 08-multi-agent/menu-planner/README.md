![Stage 8: Multi-Agent Systems](../assets/banner.svg)

<sub>[Roadmap](../../README.md) › [Stage 8 — Multi-Agent Systems](../README.md) › Canteen Menu Planner</sub>

# Canteen Menu Planner

**Stage 8 project.** A CrewAI crew plans a week of lunch menus for Brightleaf's canteen from
its sales data. You choose the house rules, and the crew picks a main dish and a vegan dish for
each day. Code checks every rule and sends problems back to the crew. Then code works out the
expected portions and the shopping list, and a writer agent makes the menu card.

![Menu planner screenshot](assets/screenshot.png)

## How it works

![An analyst, a planner, and a writer work in order; code checks the plan and makes the shopping list](assets/how_it_works.svg)

1. **Rules.** Two rules always hold: a main dish and a vegan dish every day, and no main dish
   twice in the week. You can add "Meat-free Monday" and "Fish on Friday".
2. **analyst** (model and tool). A tool adds up the portions per dish from the
   [Stage 6 sales data](../../06-ai-agents/data/canteen_sales.csv). The analyst reports every
   dish with its category, price, and portions.
3. **planner** (model). It gets the report as context and plans Monday to Friday as structured
   output (`output_pydantic`).
4. **plan check** (code). A guardrail checks every rule against the dish categories in the
   data. If a rule is broken, the planner gets the problems as feedback and tries again, at
   most twice.
5. **writer** (model). It turns the plan into a short menu card. A second guardrail checks that
   the card names every day and dish.
6. **Portions and shopping** (code). The expected portions of a dish are its average on that
   weekday, January to June, rounded up. The made-up recipes in `data/recipes.csv` turn the
   portions into a shopping list in kg, liters, and pieces.

## How it does

We planned the week with three rule sets: both rules on, only Meat-free Monday, and none. Then
we planned once more through the app. All four plans followed every rule on the first try, so
the guardrails never had to send feedback. Each plan took 4 model calls and 12 to 22 seconds
on our machine.

The guardrails are a safety net here. The tests check the feedback path with plans that break
the rules.

## What made it work

| Problem | Fix |
| --- | --- |
| gpt-oss thought for a long time on every call: a crew took 36 to 156 seconds. | `reasoning_effort="low"`, like `think="low"` in the earlier stages. |
| The sales tool had an optional category filter. The analyst asked for vegan dishes only, and the planner had no main dishes left. | A tool without options: it always returns the whole table. |
| On a retry, CrewAI replaces the task's context with the feedback. Without the report, the planner made up dishes. | The feedback names the rules and every allowed dish. |
| A shopping list needs exact sums. | Code adds up the portions and the amounts. The model only picks dishes and writes text. |
| `crew.usage_metrics` counts the calls of a shared model twice. | The app counts model calls with CrewAI events. |

## From the notebooks

| Notebook | Used here for |
| --- | --- |
| [Stage 8 · 2 · CrewAI](../02_crewai.ipynb) | agents, tasks, a sequential crew, structured output, guardrails, counting calls |
| [Stage 8 · 1 · Workflow patterns](../01_workflow_patterns.ipynb) | a chain of fixed steps with gates in code |
| [Stage 7 · 2 · Reflection](../../07-langgraph/02_reflection.ipynb) | a code critic, feedback, and a limit on the rounds |
| [Stage 6 · 3 · Data agents](../../06-ai-agents/03_data_agents.ipynb) | the canteen sales data |

## Run it

```bash
ollama pull gpt-oss:20b
uv run python 08-multi-agent/menu-planner/app.py
```

Open <http://127.0.0.1:7871>, choose the rules, and press **Plan the week**. Use `PORT=8000` to
change the port. The planner turns CrewAI's telemetry off before it imports CrewAI, so nothing
leaves your computer.

**Limits.** The forecast is a simple average. It knows nothing about holidays or the weather.
It also comes from days with all eight dishes on sale, so it does not show how the guests
split between two dishes. The recipes are made up. The card check looks only for the days and
the dish names.

## Project structure

```text
menu-planner/
├── menu_planner.py   # data, rules, checks, the crew, portions, and the shopping list (no UI)
├── app.py            # the Gradio page and its handler
├── data/recipes.csv  # made-up ingredients per portion
├── assets/           # the screenshot and the diagram
└── tests/            # every check, the shopping list, and the crew setup, without Ollama
```

## Tests

```bash
uv run pytest 08-multi-agent/menu-planner
```

The tests run without Ollama. They check:

- the rules text for each choice of options,
- every rule check, with plans that break one rule each,
- the feedback, which names the rules and the allowed dishes,
- the card check, the weekday forecast, and the shopping list with its units,
- the crew: three agents and tasks in order, the context, and the plan guardrail,
- clear errors for a missing model, a plan that never passes, and Ollama that is not running,
- the Gradio handler: the card, the tables, the status line, and the error messages.
