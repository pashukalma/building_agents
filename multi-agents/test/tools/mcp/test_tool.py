"""Tests for framework.tools.mcp.tool."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from framework.data_structures import ToolCall
from framework.tools.mcp.tool import MCPTool


def _make_tool(
    server_name: str = "demo",
    raw_tool_name: str = "search",
    call_result=None,
    side_effect: Exception | None = None,
) -> tuple[MCPTool, AsyncMock]:
    session = AsyncMock()
    if side_effect is not None:
        session.call_tool.side_effect = side_effect
    else:
        session.call_tool.return_value = call_result

    provider = MagicMock()
    provider.name = server_name
    provider.session = AsyncMock(return_value=session)

    tool = MCPTool(
        provider=provider,
        name=f"mcp__{server_name}__{raw_tool_name}",
        desc="Searches items",
        params_json_schema={
            "type": "object",
            "properties": {"q": {"type": "string"}},
        },
    )
    return tool, session


class TestMCPTool:
    def test_metadata_properties(self) -> None:
        tool, _ = _make_tool()
        assert tool.name == "mcp__demo__search"
        assert tool.description == "Searches items"
        assert "q" in tool.parameters_json_schema["properties"]

    @pytest.mark.asyncio
    async def test_strips_prefix_and_returns_dumped_content(self) -> None:
        item = MagicMock()
        item.model_dump.return_value = {"type": "text", "text": "hello"}
        fake_result = SimpleNamespace(content=[item], isError=False)

        tool, session = _make_tool(call_result=fake_result)
        tc = ToolCall(tool_name=tool.name, arguments={"q": "python"})

        res = await tool(tc)

        session.call_tool.assert_awaited_once_with(
            name="search",
            arguments={"q": "python"},
        )
        assert not res.error
        assert res.content == [{"type": "text", "text": "hello"}]

    @pytest.mark.asyncio
    async def test_propagates_mcp_is_error_flag(self) -> None:
        item = MagicMock()
        item.model_dump.return_value = {"type": "text", "text": "bad query"}
        fake_result = SimpleNamespace(content=[item], isError=True)

        tool, _ = _make_tool(call_result=fake_result)
        tc = ToolCall(tool_name=tool.name, arguments={"q": ""})

        res = await tool(tc)

        assert res.error
        assert res.content == [{"type": "text", "text": "bad query"}]

    @pytest.mark.asyncio
    async def test_exception_returns_formatted_json_error(self) -> None:
        tool, _ = _make_tool(side_effect=RuntimeError("rpc timeout"))
        tc = ToolCall(tool_name=tool.name, arguments={"q": "x"})

        res = await tool(tc)

        assert res.error
        payload = json.loads(res.content)
        assert payload["error_type"] == "RuntimeError"
        assert "rpc timeout" in payload["message"]