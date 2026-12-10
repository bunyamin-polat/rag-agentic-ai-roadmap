"""An MCP server for Brightleaf's canteen: sales tools and a dish list.

It runs over HTTP by default, at http://127.0.0.1:8002/mcp:

    uv run python 09-mcp/servers/canteen_server.py

Or over stdio:

    uv run python 09-mcp/servers/canteen_server.py --stdio
"""

import sys
from pathlib import Path

import pandas as pd
from mcp.server.fastmcp import FastMCP

SALES = Path(__file__).parents[2] / "06-ai-agents" / "data" / "canteen_sales.csv"
sales = pd.read_csv(SALES)
MONTHS = ["January", "February", "March", "April", "May", "June"]

mcp = FastMCP("brightleaf-canteen", host="127.0.0.1", port=8002, log_level="WARNING")


@mcp.tool()
def dish_sales() -> str:
    """Portions sold per dish from January to June, with the category and the price in EUR."""
    table = sales.groupby(["dish", "category", "price"], as_index=False).agg(
        portions=("portions", "sum")
    )
    return table.sort_values("portions", ascending=False).to_string(index=False)


@mcp.tool()
def monthly_portions(dish: str) -> str:
    """Portions of one dish per month, January to June. Use the dish name from dish_sales."""
    rows = sales[sales["dish"].str.lower() == dish.lower()]
    if rows.empty:
        return f"No dish {dish!r}. Dishes: {', '.join(sorted(sales['dish'].unique()))}"
    totals = dict.fromkeys(range(1, 7), 0)
    for date, portions in zip(rows["date"], rows["portions"], strict=True):
        totals[int(date[5:7])] += int(portions)  # dates look like 2026-03-14
    return "\n".join(f"{MONTHS[month - 1]}: {total}" for month, total in totals.items())


@mcp.resource("canteen://dishes")
def dishes() -> str:
    """Every dish with its category."""
    pairs = sales[["dish", "category"]].drop_duplicates().sort_values("dish")
    return "\n".join(f"{dish}: {category}" for dish, category in pairs.itertuples(index=False))


if __name__ == "__main__":
    mcp.run(transport="stdio" if "--stdio" in sys.argv else "streamable-http")
