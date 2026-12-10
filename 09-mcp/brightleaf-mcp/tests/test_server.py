"""The Brightleaf MCP server, tested in memory: no subprocess, no Ollama."""

import math

import brightleaf_server
import pytest
from mcp.shared.memory import create_connected_server_and_client_session


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_the_server_offers_read_only_tools_resources_and_prompts():
    async with create_connected_server_and_client_session(brightleaf_server.mcp._mcp_server) as s:
        tools = (await s.list_tools()).tools
        resources = (await s.list_resources()).resources
        templates = (await s.list_resource_templates()).resourceTemplates
        prompts = (await s.list_prompts()).prompts

    assert [t.name for t in tools] == [
        "search_handbook",
        "read_section",
        "dish_sales",
        "monthly_portions",
        "expected_portions",
    ]
    assert all(t.annotations and t.annotations.readOnlyHint for t in tools)
    assert sorted(str(r.uri) for r in resources) == ["canteen://dishes", "handbook://sections"]
    assert [t.uriTemplate for t in templates] == ["handbook://sections/{slug}"]
    assert sorted(p.name for p in prompts) == ["explain_rule", "suggest_lunch"]


@pytest.mark.anyio
async def test_a_tool_call_over_mcp():
    async with create_connected_server_and_client_session(brightleaf_server.mcp._mcp_server) as s:
        result = await s.call_tool("expected_portions", {"dish": "lentil soup", "day": "friday"})
        prompt = await s.get_prompt("suggest_lunch", {"day": "Friday"})

    assert result.content[0].text.startswith("Lentil soup on Friday: about ")
    assert "expected_portions" in prompt.messages[0].content.text


def test_expected_portions_is_the_weekday_average_rounded_up():
    sales = brightleaf_server.canteen_server.sales
    rows = sales[(sales["dish"] == "Salmon with rice") & (sales["weekday"] == "Monday")]
    expected = math.ceil(rows["portions"].mean())

    text = brightleaf_server.expected_portions("Salmon with rice", "Monday")

    assert text == f"Salmon with rice on Monday: about {expected} portions."


def test_expected_portions_names_the_valid_days_and_dishes():
    assert brightleaf_server.expected_portions("Pizza", "Friday").startswith("No dish 'Pizza'.")
    assert "Monday, Tuesday" in brightleaf_server.expected_portions("Lentil soup", "Sunday")
