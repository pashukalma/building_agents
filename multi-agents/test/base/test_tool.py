"""Tests for framework.base.tool."""

from typing import Any

import pytest

from framework.base.tool import AsyncBaseTool, BaseTool, Tool
from framework.data_structures.tool import ToolCall, ToolCallResult


class _SyncTool(BaseTool):
    @property
    def name(self) -> str:
        return "sync_echo"

    @property
    def description(self) -> str:
        return "Echoes input synchronously."

    @property
    def parameters_json_schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {"text": {"type": "string"}}}

    def __call__(
        self,
        tool_call: ToolCall,
        *args: Any,
        **kwargs: Any,
    ) -> ToolCallResult:
        return ToolCallResult(
            tool_call_id=tool_call.id,
            tool_name=self.name,
            content=tool_call.arguments.get("text"),
        )


class _AsyncTool(AsyncBaseTool):
    @property
    def name(self) -> str:
        return "async_echo"

    @property
    def description(self) -> str:
        return "Echoes input asynchronously."

    @property
    def parameters_json_schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {"text": {"type": "string"}}}

    async def __call__(
        self,
        tool_call: ToolCall,
        *args: Any,
        **kwargs: Any,
    ) -> ToolCallResult:
        return ToolCallResult(
            tool_call_id=tool_call.id,
            tool_name=self.name,
            content=tool_call.arguments.get("text"),
        )


class TestBaseTools:
    def test_cannot_instantiate_abstract_classes(self) -> None:
        with pytest.raises(TypeError):
            BaseTool()  # type: ignore[abstract]
        with pytest.raises(TypeError):
            AsyncBaseTool()  # type: ignore[abstract]

    def test_sync_tool_execution(self) -> None:
        tool: Tool = _SyncTool()
        tc = ToolCall(id="c1", tool_name=tool.name, arguments={"text": "hi"})
        res = tool(tc)
        assert isinstance(res, ToolCallResult)
        assert res.tool_call_id == "c1"
        assert res.tool_name == "sync_echo"
        assert res.content == "hi"
        assert res.error is None

    @pytest.mark.asyncio
    async def test_async_tool_execution(self) -> None:
        tool = _AsyncTool()
        tc = ToolCall(id="c2", tool_name=tool.name, arguments={"text": "hey"})
        res = await tool(tc)
        assert res.tool_call_id == "c2"
        assert res.tool_name == "async_echo"
        assert res.content == "hey"
        assert res.error is None