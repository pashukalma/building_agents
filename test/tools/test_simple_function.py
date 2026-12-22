"""Tests for framework.tools.simple_function."""

import json
from typing import Any

import pytest

from framework.data_structures import ToolCall
from framework.tools.simple_function import (
    AsyncSimpleFunctionTool,
    SimpleFunctionTool,
    function_signature_to_json_schema,
)


def _sample_sync(
    name: str,
    count: int = 1,
    ratio: float = 0.5,
    flag: bool = False,
    untyped=None,
    *args: Any,
    **kwargs: Any,
) -> str:
    """Sample sync function."""
    return f"{name}:{count}:{ratio}:{flag}"


def _no_doc(x: int) -> int:
    return x * 2


def _boom_sync(x: int) -> int:
    raise ValueError(f"bad:{x}")


async def _sample_async(text: str, upper: bool = False) -> str:
    """Sample async function."""
    return text.upper() if upper else text


async def _boom_async(x: int) -> int:
    raise RuntimeError(f"async-bad:{x}")


class TestFunctionSignatureToJsonSchema:
    def test_maps_types_required_and_skips_varargs(self) -> None:
        schema = function_signature_to_json_schema(_sample_sync)
        assert schema["type"] == "object"
        props = schema["properties"]
        assert props["name"] == {"type": "string"}
        assert props["count"] == {"type": "integer"}
        assert props["ratio"] == {"type": "number"}
        assert props["flag"] == {"type": "boolean"}
        assert props["untyped"] == {}
        assert "args" not in props
        assert "kwargs" not in props
        assert schema["required"] == ["name", "untyped"]


class TestSimpleFunctionTool:
    def test_metadata_defaults_and_override(self) -> None:
        tool = SimpleFunctionTool(_sample_sync)
        assert tool.name == "_sample_sync"
        assert tool.description == "Sample sync function."

        override = SimpleFunctionTool(_no_doc, desc="Custom desc")
        assert override.description == "Custom desc"

        fallback = SimpleFunctionTool(_no_doc)
        assert fallback.description == "Tool for _no_doc"

    def test_success_execution(self) -> None:
        tool = SimpleFunctionTool(_sample_sync)
        tc = ToolCall(
            tool_name=tool.name,
            arguments={"name": "job", "count": 2, "untyped": None},
        )
        res = tool(tc)
        assert not res.error
        assert res.content == "job:2:0.5:False"

    def test_validation_error_returns_error_result(self) -> None:
        tool = SimpleFunctionTool(_no_doc)
        tc = ToolCall(tool_name=tool.name, arguments={"x": "wrong"})
        res = tool(tc)
        assert res.error
        payload = json.loads(res.content)
        assert payload["error_type"] == "ValidationError"

    def test_execution_exception_returns_formatted_error(self) -> None:
        tool = SimpleFunctionTool(_boom_sync)
        tc = ToolCall(tool_name=tool.name, arguments={"x": 9})
        res = tool(tc)
        assert res.error
        payload = json.loads(res.content)
        assert payload["error_type"] == "ValueError"
        assert "bad:9" in payload["message"]


class TestAsyncSimpleFunctionTool:
    @pytest.mark.asyncio
    async def test_success_execution(self) -> None:
        tool = AsyncSimpleFunctionTool(_sample_async)
        assert tool.name == "_sample_async"
        assert tool.description == "Sample async function."
        tc = ToolCall(
            tool_name=tool.name,
            arguments={"text": "hello", "upper": True},
        )
        res = await tool(tc)
        assert not res.error
        assert res.content == "HELLO"

    @pytest.mark.asyncio
    async def test_validation_error_returns_error_result(self) -> None:
        tool = AsyncSimpleFunctionTool(_sample_async)
        tc = ToolCall(tool_name=tool.name, arguments={})
        res = await tool(tc)
        assert res.error
        payload = json.loads(res.content)
        assert payload["error_type"] == "ValidationError"

    @pytest.mark.asyncio
    async def test_execution_exception_returns_formatted_error(self) -> None:
        tool = AsyncSimpleFunctionTool(_boom_async)
        tc = ToolCall(tool_name=tool.name, arguments={"x": 7})
        res = await tool(tc)
        assert res.error
        payload = json.loads(res.content)
        assert payload["error_type"] == "RuntimeError"
        assert "async-bad:7" in payload["message"]