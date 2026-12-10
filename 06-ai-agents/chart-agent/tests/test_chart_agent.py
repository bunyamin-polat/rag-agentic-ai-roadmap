"""Tests for chart_agent.py: loading, the numbers behind a chart, the tools, and the agent."""

from pathlib import Path

import pandas as pd
import pytest
from chart_agent import (
    ChartError,
    ChartSession,
    ask,
    build_agent,
    chart_numbers,
    describe,
    group_columns,
    load_table,
    numeric_columns,
)
from fakes import scripted

SAMPLE = Path(__file__).parents[2] / "data" / "canteen_sales.csv"


@pytest.fixture
def table():
    return load_table(SAMPLE)


def test_a_date_column_gives_month_and_weekday(table):
    assert {"month", "weekday"} <= set(table.columns)
    assert table["month"].iloc[0] == "January" and table["weekday"].iloc[0] == "Thursday"
    assert group_columns(table) == ["weekday", "dish", "category", "month"]
    assert numeric_columns(table) == ["price", "portions"]


def test_describe_lists_values_in_calendar_order(table):
    text = describe(table)
    assert text.startswith("1032 rows.")
    assert "- month (text): January, February, March, April, May, June" in text
    assert "- weekday (text): Monday, Tuesday, Wednesday, Thursday, Friday" in text


def test_chart_numbers_match_pandas(table):
    by_dish = chart_numbers(table, "dish", "portions", "sum")
    assert by_dish.equals(table.groupby("dish")["portions"].sum().sort_values(ascending=False))

    soup = chart_numbers(table, "month", "portions", "sum", "dish", "Lentil soup")
    assert list(soup.index) == ["January", "February", "March", "April", "May", "June"]
    assert (
        soup["January"]
        == table[(table.dish == "Lentil soup") & (table.month == "January")]["portions"].sum()
    )


def test_half_a_filter_means_all_rows_and_a_wrong_value_is_an_error(table):
    assert (
        chart_numbers(table, "category", "portions", "sum", "category", None).sum()
        == table["portions"].sum()
    )
    with pytest.raises(ChartError, match="no value 'Pizza'"):
        chart_numbers(table, "dish", "portions", "sum", "dish", "Pizza")


def test_count_and_mean(table):
    assert chart_numbers(table, "category", "portions", "count")["fish"] == 129
    mean = chart_numbers(table, "weekday", "portions", "mean", "dish", "Salmon with rice")
    assert mean.idxmax() == "Friday"


def test_load_rejects_an_empty_file(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_text("a,b\n")
    with pytest.raises(ChartError, match="no rows"):
        load_table(empty)


def test_load_rejects_a_table_without_a_column_to_group_by(tmp_path):
    numbers = tmp_path / "numbers.csv"
    numbers.write_text("a,b\n1,2\n3,4\n")
    with pytest.raises(ChartError, match="text column"):
        load_table(numbers)


def test_a_pie_with_negative_numbers_is_an_error(tmp_path):
    table = pd.DataFrame({"team": ["A", "B"], "change": [5.0, -3.0]})
    session = ChartSession(table, folder=tmp_path)
    _, make_chart = session.tools()

    text = make_chart.invoke({"kind": "pie", "x": "team", "y": "change"})

    assert text.startswith("Error: a pie chart needs")
    assert session.charts == []


def test_the_chart_schema_comes_from_the_table(table):
    describe_data, make_chart = ChartSession(table).tools()
    schema = make_chart.args
    assert schema["x"]["enum"] == ["weekday", "dish", "category", "month"]
    assert schema["y"]["enum"] == ["price", "portions", "count"]
    assert "1032 rows." in describe_data.invoke({})


def test_the_agent_draws_a_chart(table, tmp_path):
    session = ChartSession(table, folder=tmp_path)
    args = {"kind": "bar", "x": "category", "y": "portions", "how": "sum"}
    agent = build_agent(session, model=scripted(args, "Vegan dishes sold the most."))

    text, chart = ask(agent, session, "Portions per category, please.")

    assert text == "Vegan dishes sold the most."
    assert chart is not None
    assert chart.path.exists() and chart.path.parent == tmp_path
    assert chart.title == "sum of portions per category"
    assert chart.numbers.equals(
        table.groupby("category")["portions"].sum().sort_values(ascending=False)
    )


def test_an_error_goes_back_to_the_model_and_no_chart_is_drawn(table, tmp_path):
    session = ChartSession(table, folder=tmp_path)
    args = {
        "kind": "bar",
        "x": "dish",
        "y": "portions",
        "filter_column": "dish",
        "filter_value": "Pizza",
    }
    agent = build_agent(session, model=scripted(args, "There is no pizza in the table."))

    text, chart = ask(agent, session, "Pizza sales?")

    assert chart is None and session.charts == []
    assert text == "There is no pizza in the table."
    assert isinstance(table, pd.DataFrame)
