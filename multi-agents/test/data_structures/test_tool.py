"""Tests for framework.data_structures.tool."""

import uuid

import pytest
from pydantic import ValidationError

from framework.data_structures.tool import ToolCall, ToolCallResult


class TestToolCall:
    def test_auto_generates_unique_uuid_id(self) -> None:
        tc1 = ToolCall(tool_name="read_file", arguments={"path": "a.txt"})
        tc2 = ToolCall(tool_name="read_file", arguments={"path": "a.txt"})
        assert str(uuid.UUID(tc1.id)) == tc1.id
        assert tc1.id != tc2.id

    def test_explicit_fields_and_round_trip(self) -> None:
        tc = ToolCall(
            id="call-1",
            tool_name="run_python",
            arguments={"code": "print(1)"},
        )
        assert ToolCall.model_validate_json(tc.model_dump_json()) == tc

    def test_missing_required_fields_raises(self) -> None:
        with pytest.raises(ValidationError):
            ToolCall(tool_name="read_file")  # type: ignore[call-arg]


class TestToolCallResult:
    def test_success_defaults(self) -> None:
        res = ToolCallResult(tool_call_id="call-1", content="ok")
        assert res.tool_call_id == "call-1"
        assert res.tool_name is None
        assert res.content == "ok"
        assert res.error is None

    def test_error_and_tool_name_round_trip(self) -> None:
        res = ToolCallResult(
            tool_call_id="call-2",
            tool_name="read_file",
            content=None,
            error="FileNotFoundError: missing.txt",
        )
        assert ToolCallResult.model_validate_json(res.model_dump_json()) == res