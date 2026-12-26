"""An agent that draws charts of a CSV file with fixed tools: it never writes code.

* **Fixed tools** (Notebook 3): `describe_data` shows the columns and their values, and
  `make_chart` draws a bar, line, or pie chart from a few parameters. The model only picks the
  parameters; our code groups the table and draws. So the numbers of a chart always fit its
  title. The model can still pick a wrong parameter, and the title shows which one it picked.
* **Parameters from the data.** The allowed columns and filter values become enums in the tool
  schema, built for each file. The model cannot ask for a column that does not exist.
* **Dates.** A date column also gives a `month` and a `weekday` column, in calendar order.

This module has no web UI code, so it can be tested without Gradio or Ollama (see tests/).
"""

import datetime as dt
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")  # draw into files, never into a window
import matplotlib.pyplot as plt
import pandas as pd
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from pydantic import Field, create_model

from roadmap import get_chat_model

MONTHS = list(pd.date_range("2000-01-01", periods=12, freq="MS").month_name())
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MAX_GROUPS = 25  # more bars or slices than this are hard to read
MAX_VALUES = 30  # text columns with more distinct values are not offered as filters

SYSTEM_PROMPT = (
    "You draw charts of the user's table with your tools. Use describe_data when you do not "
    "know the columns. Pick the chart: a line for a change over months or weekdays, a pie for "
    "the parts of a whole, a bar otherwise. Every condition in the request (a month, a dish, a "
    "category) must be a filter. After the chart, say in one or two sentences what it shows, "
    "with numbers taken from the tool result, never from memory. If the table cannot answer "
    "the request, say so in one sentence."
)


class ChartError(Exception):
    """A request that the table cannot answer, such as a filter that leaves no rows."""


def load_table(path: str | Path) -> pd.DataFrame:
    """Read a CSV file. A date column also gives `month` and `weekday` columns."""
    table = pd.read_csv(path)
    if table.empty:
        raise ChartError("The file has no rows.")
    for column in list(table.columns):
        if is_text(table[column]) and "date" in column.lower():
            dates = pd.to_datetime(table[column], errors="coerce")
            if dates.notna().all():
                table[column] = dates
                if "month" not in table.columns:
                    table["month"] = dates.dt.month_name()
                if "weekday" not in table.columns:
                    table["weekday"] = dates.dt.day_name()
    if not group_columns(table):
        raise ChartError(
            f"The table needs a text column with at most {MAX_VALUES} values to group by."
        )
    return table


def is_text(values: pd.Series) -> bool:
    """True for a text column. In pandas 3 its type is `str`, in older versions `object`."""
    return pd.api.types.is_string_dtype(values) or pd.api.types.is_object_dtype(values)


def numeric_columns(table: pd.DataFrame) -> list[str]:
    """The columns that hold numbers."""
    return [c for c in table.columns if pd.api.types.is_numeric_dtype(table[c])]


def group_columns(table: pd.DataFrame) -> list[str]:
    """Columns to group by: text columns with not too many values."""
    return [c for c in table.columns if is_text(table[c]) and table[c].nunique() <= MAX_VALUES]


def calendar_order(column: str, values) -> list:
    """Months and weekdays in calendar order; anything else as it is."""
    order = MONTHS if column == "month" else WEEKDAYS if column == "weekday" else None
    return [v for v in order if v in set(values)] if order else list(values)


def describe(table: pd.DataFrame) -> str:
    """The columns of the table, their types, and the values of the text columns."""
    lines = [f"{len(table)} rows."]
    for column in table.columns:
        if column in group_columns(table):
            values = calendar_order(column, sorted(table[column].unique()))
            lines.append(f"- {column} (text): {', '.join(map(str, values))}")
        elif column in numeric_columns(table):
            lines.append(f"- {column} (number): {table[column].min()} to {table[column].max()}")
        else:
            lines.append(f"- {column} ({table[column].dtype})")
    return "\n".join(lines)


@dataclass
class Chart:
    """A chart that was drawn: its file, its numbers, and its title."""

    path: Path
    numbers: pd.Series
    title: str


def chart_numbers(table, x, y, how, filter_column=None, filter_value=None) -> pd.Series:
    """The numbers behind a chart: `y` per value of `x`, after the filter."""
    rows = table
    if filter_column and filter_value:  # a filter needs both; half a filter means all rows
        if filter_value not in set(table[filter_column].astype(str)):
            raise ChartError(f"{filter_column} has no value {filter_value!r}.")
        rows = table[table[filter_column].astype(str) == filter_value]
    numbers = rows.groupby(x).size() if how == "count" else rows.groupby(x)[y].agg(how)
    if numbers.empty:
        raise ChartError("No rows are left after the filter.")
    if x in ("month", "weekday"):
        return numbers.reindex(calendar_order(x, numbers.index))
    return numbers.sort_values(ascending=False).head(MAX_GROUPS)


def draw(numbers: pd.Series, kind: str, title: str, folder: Path) -> Path:
    """Draw the numbers as a bar, line, or pie chart, into a new PNG file."""
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    labels, values = [str(i) for i in numbers.index], numbers.to_numpy(dtype=float)
    if kind == "bar":
        ax.bar(labels, values, color="#4C72B0")
        ax.tick_params(axis="x", labelrotation=25)
    elif kind == "line":
        ax.plot(labels, values, marker="o", color="#4C72B0")
    else:
        ax.pie(values, labels=labels, autopct="%1.0f%%")
    ax.set_title(title, fontsize=11)
    if kind != "pie":
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    folder.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkstemp(suffix=".png", dir=folder)[1])
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


@dataclass
class ChartSession:
    """One table, its tools, and the charts drawn so far."""

    table: pd.DataFrame
    folder: Path = field(default_factory=lambda: Path(tempfile.mkdtemp(prefix="charts-")))
    charts: list[Chart] = field(default_factory=list)

    def chart_arguments(self):
        """The schema of make_chart: the allowed columns come from this table."""
        groups = tuple(group_columns(self.table))
        numbers = (*numeric_columns(self.table), "count")
        return create_model(
            "ChartArguments",
            kind=(Literal["bar", "line", "pie"], Field(description="the chart type")),
            x=(Literal[groups], Field(description="the column for the bars, points, or slices")),
            y=(Literal[numbers], Field(description="the number to show; count = rows")),
            how=(Literal["sum", "mean", "count"], Field("sum", description="how to combine y")),
            filter_column=(
                Literal[groups] | None,
                Field(None, description="leave empty (with filter_value) to use all rows"),
            ),
            filter_value=(str | None, Field(None, description="an exact value of filter_column")),
        )

    def tools(self) -> list:
        """The two tools of the agent, bound to this table."""
        table = self.table

        @tool
        def describe_data() -> str:
            """The columns of the table, their types, and the values of the text columns."""
            return describe(table)

        @tool(args_schema=self.chart_arguments())
        def make_chart(kind, x, y, how="sum", filter_column=None, filter_value=None) -> str:
            """Draw a chart of `y` per value of `x` (sum, mean, or count of rows), optionally
            only for the rows where `filter_column` equals `filter_value`. Returns the numbers."""
            if y == "count":
                how = "count"
            try:
                numbers = chart_numbers(table, x, y, how, filter_column, filter_value)
            except ChartError as error:
                return f"Error: {error}"
            if kind == "pie" and (numbers < 0).any():
                return "Error: a pie chart needs numbers of zero or more. Try a bar chart."
            measure = "rows" if how == "count" else f"{how} of {y}"
            where = f", {filter_column} = {filter_value}" if filter_column and filter_value else ""
            title = f"{measure} per {x}{where}"
            path = draw(numbers, kind, title, self.folder)
            self.charts.append(Chart(path, numbers, title))
            return f"Chart drawn: {title}.\n{numbers.round(2).to_string()}"

        return [describe_data, make_chart]


def build_agent(session: ChartSession, model=None):
    """The chart agent for one table."""
    middleware: list = [ModelCallLimitMiddleware(run_limit=8, exit_behavior="end")]
    return create_agent(
        model or get_chat_model(max_tokens=4096),
        tools=session.tools(),
        system_prompt=SYSTEM_PROMPT + f" Today is {dt.date.today().isoformat()}.",
        middleware=middleware,
    )


def ask(agent, session: ChartSession, request: str) -> tuple[str, Chart | None]:
    """Run one request. Returns the agent's text and the last chart it drew (or None)."""
    before = len(session.charts)
    result = agent.invoke({"messages": [{"role": "user", "content": request}]})
    last = result["messages"][-1]
    text = str(last.content).strip() if isinstance(last, AIMessage) else ""
    chart = session.charts[-1] if len(session.charts) > before else None
    return text, chart
