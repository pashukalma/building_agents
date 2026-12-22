"""Tests for framework.tools.pydantic_function."""

import json

import pytest
from pydantic import BaseModel, Field

from framework.data_structures import ToolCall
from framework.tools.pydantic_function import (
    AsyncPydanticFunctionTool,
    PydanticFunctionTool,
)


class _AddParams(BaseModel):
    a: int = Field(description="First number")
    b: int = Field(description="Second number")


def _add_sync(params: _AddParams) -> int:
    """Add two integers."""
    return params.a + params.b


def _no_doc_sync(params: _AddParams) -> int:
    return params.a - params.b


def _boom_sync(params: _AddParams) -> int:
    raise RuntimeError("sync boom")


async def _add_async(params: _AddParams) -> int:
    """Async add two integers."""
    return params.a + params.b


async def _boom_async(params: _AddParams) -> int:
    raise ValueError("async boom")


class TestPydanticFunctionValidation:
    def test_missing_params_arg_raises(self) -> None:
        def _bad(x: int) -> int:
            return x

        with pytest.raises(RuntimeError, match="Missing `params` argument"):
            PydanticFunctionTool(_bad)  # type: ignore[arg-type]

    def test_unannotated_params_raises(self) -> None:
        def _bad(params) -> int:
            return 1

        with pytest.raises(RuntimeError, match="must have type annotation"):
            PydanticFunctionTool(_bad)  # type: ignore[arg-type]

    def test_non_basemodel_params_raises(self) -> None:
        def _bad(params: dict) -> int:
            return 1

        with pytest.raises(RuntimeError, match="not a subclass"):
            PydanticFunctionTool(_bad)  # type: ignore[arg-type]


class TestPydanticFunctionTool:
    def test_metadata_and_schema(self) -> None:
        tool = PydanticFunctionTool(_add_sync)
        assert tool.name == "_add_sync"
        assert tool.description == "Add two integers."
        assert tool.parameters_json_schema == _AddParams.model_json_schema()

        assert PydanticFunctionTool(_no_doc_sync, desc="Sub").description == "Sub"
        assert PydanticFunctionTool(_no_doc_sync).description == "Tool for _no_doc_sync"

    def test_success_execution(self) -> None:
        tool = PydanticFunctionTool(_add_sync)
        tc = ToolCall(tool_name=tool.name, arguments={"a": 3, "b": 4})
        res = tool(tc)
        assert not res.error
        assert res.content == "7"

    def test_invalid_arguments_return_error(self) -> None:
        tool = PydanticFunctionTool(_add_sync)
        tc = ToolCall(tool_name=tool.name, arguments={"a": "bad", "b": 4})
        res = tool(tc)
        assert res.error
        payload = json.loads(res.content)
        assert payload["error_type"] == "ValidationError"

    def test_execution_exception_returns_error(self) -> None:
        tool = PydanticFunctionTool(_boom_sync)
        tc = ToolCall(tool_name=tool.name, arguments={"a": 1, "b": 2})
        res = tool(tc)
        assert res.error
        payload = json.loads(res.content)
        assert payload["error_type"] == "RuntimeError"
        assert "sync boom" in payload["message"]


class TestAsyncPydanticFunctionTool:
    @pytest.mark.asyncio
    async def test_success_execution(self) -> None:
        tool = AsyncPydanticFunctionTool(_add_async)
        assert tool.name == "_add_async"
        assert tool.description == "Async add two integers."
        tc = ToolCall(tool_name=tool.name, arguments={"a": 10, "b": 5})
        res = await tool(tc)
        assert not res.error
        assert res.content == "15"

    @pytest.mark.asyncio
    async def test_invalid_arguments_return_error(self) -> None:
        tool = AsyncPydanticFunctionTool(_add_async)
        tc = ToolCall(tool_name=tool.name, arguments={"a": 1})
        res = await tool(tc)
        assert res.error
        payload = json.loads(res.content)
        assert payload["error_type"] == "ValidationError"

    @pytest.mark.asyncio
    async def test_execution_exception_returns_error(self) -> None:
        tool = AsyncPydanticFunctionTool(_boom_async)
        tc = ToolCall(tool_name=tool.name, arguments={"a": 1, "b": 2})
        res = await tool(tc)
        assert res.error
        payload = json.loads(res.content)
        assert payload["error_type"] == "ValueError"
        assert "async boom" in payload["message"]