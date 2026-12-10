"""The Brightleaf MCP server: the handbook, the canteen sales, and a portion forecast in one server.

It reuses the tools of the Stage 9 handbook and canteen servers and adds one for menu planning.
Every tool only reads. Any MCP client can use the server, not only the app in this folder.

    uv run python 09-mcp/brightleaf-mcp/brightleaf_server.py          # stdio
    uv run python 09-mcp/brightleaf-mcp/brightleaf_server.py --http   # http://127.0.0.1:8003/mcp
"""

import math
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

sys.path.insert(0, str(Path(__file__).parent.parent / "servers"))
import canteen_server  # pyright: ignore[reportMissingImports]
import handbook_server  # pyright: ignore[reportMissingImports]

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
READ_ONLY = ToolAnnotations(readOnlyHint=True)

mcp = FastMCP("brightleaf", host="127.0.0.1", port=8003, log_level="WARNING")


def expected_portions(dish: str, day: str) -> str:
    """Portions to cook of one dish on a weekday: its average on that weekday, rounded up."""
    sales = canteen_server.sales
    if day.title() not in DAYS:
        return f"No weekday {day!r}. Days: {', '.join(DAYS)}"
    rows = sales[(sales["dish"].str.lower() == dish.lower()) & (sales["weekday"] == day.title())]
    if rows.empty:
        return f"No dish {dish!r}. Dishes: {', '.join(sorted(sales['dish'].unique()))}"
    portions = math.ceil(rows["portions"].mean())
    return f"{rows['dish'].iloc[0]} on {day.title()}: about {portions} portions."


for tool in (
    handbook_server.search_handbook,
    handbook_server.read_section,
    canteen_server.dish_sales,
    canteen_server.monthly_portions,
    expected_portions,
):
    mcp.add_tool(tool, annotations=READ_ONLY)

mcp.resource("handbook://sections")(handbook_server.section_list)
mcp.resource("handbook://sections/{slug}")(handbook_server.section)
mcp.resource("canteen://dishes")(canteen_server.dishes)
mcp.prompt()(handbook_server.explain_rule)


@mcp.prompt()
def suggest_lunch(day: str) -> str:
    """A prompt that asks for a lunch suggestion for one weekday, with the portions to cook."""
    return (
        f"Suggest a main dish and a vegan dish for {day} at Brightleaf's canteen. Use dish_sales "
        "to see the dishes, and expected_portions for the portions of each dish on that day."
    )


if __name__ == "__main__":
    mcp.run(transport="streamable-http" if "--http" in sys.argv else "stdio")
