![Stage 6: AI Agents](../assets/banner.svg)

<sub>[Roadmap](../../README.md) › [Stage 6 — AI Agents](../README.md) › Chart Agent</sub>

# Chart Agent

**Stage 6 project.** Load a CSV file and ask for a chart in plain English: "How did the soup
change from month to month?" An agent picks the chart type, the columns, and a filter, and fixed
code groups the table and draws. You get the chart, the numbers behind it, and one or two
sentences about it. The model never writes code.

![Chart agent screenshot](assets/screenshot.png)

## How it works

![The agent picks the values for a fixed chart tool, and code draws the chart](assets/how_it_works.svg)

1. **The table.** Any CSV file, or the made-up canteen sales from Notebook 3. A date column also
   gives `month` and `weekday` columns, so the agent can group by them, in calendar order.
2. **The tools** (Notebook 3). `describe_data` lists the columns and the values of the text
   columns. `make_chart` draws a bar, line, or pie chart of a number per group: the sum, the
   mean, or the count of rows, optionally for one filter value.
3. **A schema from the file.** The allowed columns of `make_chart` are built from the loaded
   file, as enums (Notebook 2). The model cannot ask for a column that does not exist, and a
   filter value that does not exist comes back as an error text.
4. **The answer.** The chart, a table of its numbers, and the agent's sentences, with numbers
   taken from the tool result.

## How it does

We sent six requests about the canteen sales and checked each chart against the numbers
computed directly with pandas:

- the total portions per dish,
- the lentil soup per month,
- the salmon per weekday,
- the share of each category,
- the best dish in June,
- the vegan dishes per month.

With the final tool schema, all six charts were right. A chart took 3 to 9 seconds on our machine.

The agent sometimes picks the mean instead of the sum: the soup per month as the average
portions per day, which is fair when months have different numbers of days. The chart title
always says which one it is.

## What made it work

| Problem | Fix |
| --- | --- |
| A model-written chart in Notebook 3 dropped five of six months without an error. | Fixed tools: the model picks parameters, our code draws. |
| For "total portions per dish", the agent set a filter column without a value, and the tool refused: 4 of 6 right. | A filter needs both parts; half a filter now means all rows, and the schema says so. Then 6 of 6. |
| Text columns are not `object` columns in pandas 3. | The check accepts both string and object columns. |

## From the notebooks

| Notebook | Used here for |
| --- | --- |
| [Stage 6 · 3 · Data agents](../03_data_agents.ipynb) | fixed tools instead of model-written code, and why |
| [Stage 6 · 2 · Agents with LangChain](../02_langchain_agents.ipynb) | `create_agent`, enums in the tool schema, the call limit |

## Run it

```bash
ollama pull gpt-oss:20b
uv run python 06-ai-agents/chart-agent/app.py
```

Open <http://127.0.0.1:7869>, press **Use the sample data** or upload a CSV file, and ask for a
chart. Use `PORT=8000` to change the port.

**Limits.** One number per chart, grouped by one column, with at most one filter. Text columns
with more than 30 different values cannot be used for groups or filters, and a chart shows at
most 25 groups. Your file stays on your computer.

## Project structure

```text
chart-agent/
├── chart_agent.py   # loading, the numbers behind a chart, drawing, the tools, the agent
├── app.py           # the Gradio page and its event handlers
├── assets/          # the screenshot and the diagram
└── tests/           # a scripted tool-calling model: the real agent loop runs without Ollama
```

## Tests

```bash
uv run pytest 06-ai-agents/chart-agent
```

The tests run without Ollama. They check:

- month and weekday columns from a date, in calendar order,
- the numbers behind a chart against pandas, with sum, mean, count, and filters,
- half a filter, a filter value that does not exist, and an empty file,
- a table without a text column to group by, and a pie chart with negative numbers,
- the tool schema built from the table's columns,
- the whole agent loop with a scripted model, with and without a chart,
- the Gradio handlers: the sample data, a bad file, no data, and Ollama errors.
