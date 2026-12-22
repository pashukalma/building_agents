"""Tests for framework.tools.utils."""

from framework.data_structures import ToolCall
from framework.tools.utils import validate_tool_call_arguments


class TestValidateToolCallArguments:
    def test_valid_arguments_return_none(self) -> None:
        schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}, "count": {"type": "integer"}},
            "required": ["name"],
        }
        tc = ToolCall(tool_name="demo", arguments={"name": "alice", "count": 3})
        assert validate_tool_call_arguments(tc, schema) is None

    def test_missing_required_field_returns_error_dict(self) -> None:
        schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        }
        tc = ToolCall(tool_name="demo", arguments={})
        err = validate_tool_call_arguments(tc, schema)
        assert err is not None
        assert err["error_type"] == "ValidationError"
        assert "name" in err["message"]

    def test_wrong_type_returns_error_dict(self) -> None:
        schema = {
            "type": "object",
            "properties": {"count": {"type": "integer"}},
            "required": ["count"],
        }
        tc = ToolCall(tool_name="demo", arguments={"count": "not-an-int"})
        err = validate_tool_call_arguments(tc, schema)
        assert err is not None
        assert err["error_type"] == "ValidationError"
        assert "not-an-int" in err["message"]