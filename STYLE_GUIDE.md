# Style guide

Every notebook, README, diagram, and Python file in this roadmap follows the same rules. This page
lists them, so new parts look and read like the old ones.

## Language

- Plain English at about B2 level, with American spelling.
- One idea per sentence. Most sentences have 12 to 18 words, and none has more than 30.
- Active voice and common words: use, so, help. No idioms and no slang.
- A technical term is explained where it first appears, and again in the key terms of the stage
  README.
- Every number comes from a real run. When a result changes between runs, the text says so.

## Notebooks

| Part | Rule |
| --- | --- |
| Top | The banner of the stage, then a line that says where you are: roadmap, stage, notebook. |
| Title | `# Notebook 2 — Loaders and Chunking`, then a short introduction. |
| Start | "What you will learn" (a numbered list) and "Before you start" (models, setup, time). |
| Sections | `## 3. Title` and `### 3.1 Title`. Nothing below that. |
| End | A summary table, a "Remember" box, and a link to the next step. |
| Outputs | The notebook is saved with its outputs, run from top to bottom. |

Boxes have a fixed meaning:

| Box | Used for |
| --- | --- |
| 📖 | The definition of a term |
| 🔎 | What to notice in the output above |
| 💡 | A tip, a rule of thumb, or a side note |
| ⚠️ | Something that goes wrong easily |
| 📌 | The one thing to remember |

## Diagrams

![How to read the diagrams](assets/diagram_colors.svg)

- Diagrams are SVG files in the `assets/` folder of a stage or project, so they stay sharp at every
  size.
- One color means one thing, as shown above. Color is never the only sign: every card also has an
  icon and a name.
- A diagram uses the example of its notebook, with the same names and numbers.
- Every image has a text that describes it for people who cannot see it.

## Charts

Charts use [`roadmap.style`](src/roadmap/style.py):

```python
import matplotlib.pyplot as plt

from roadmap.style import BLUE, bar_labels, title, use_style

use_style()  # once, at the top of the notebook

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.bar(["vector", "BM25", "hybrid"], [0.84, 0.88, 0.94], color=BLUE)
bar_labels(ax, "{:.0%}")
title(ax, "Hybrid search is first most often", "share of questions with the right chunk on place 1")
```

- The title says what the chart shows, in words. The gray line under it says how to read it.
- One chart has one y-axis. Two different measures get two charts.
- One thing keeps its color in the whole notebook. The colors in `SERIES` are easy to tell apart,
  also for color-blind readers, when you use them in their order.
- Notebooks show 220 pixels per inch, and the image files for the READMEs have the same sharpness.

## READMEs

Every README starts with the banner of its stage and a line that says where you are. The rest comes
in this order:

| Stage README | Project README |
| --- | --- |
| introduction and stage map | introduction and screenshot |
| what you will learn | how it works, with a diagram |
| contents | how it does: measured results |
| before you start | what made it work: problems and fixes |
| sample data | from the notebooks |
| what the notebooks show | run it, and its limits |
| key terms | project structure |
| next | tests |

## Code

- Every module, function, and method has a docstring. The first line says what it does or returns.
- A class that a model fills (structured output) has a comment instead. Pydantic would send the
  docstring to the model.
- A comment says **why**, not what: a limit, a trap, or a decision.
- The logic of a project lives in its own module, without web page code. So the tests run without a
  browser and without a model.
- `ruff` checks the style and the docstrings, and CI runs it for every pull request.
