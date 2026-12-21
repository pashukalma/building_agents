"""Utility functions for tools."""
from typing import Any
from jsonschema import SchemaError, ValidationError, validate
from ..data_structures import ToolCall


def validate_tool_call_arguments(
    tool_call: ToolCall,
    schema: dict[str, Any],
) -> dict[str, str] | None:
    """Validate a tool call's arguments against a JSON schema."""
    try:
        validate(tool_call.arguments, schema=schema)
    except (SchemaError, ValidationError) as e:
        return {
            "error_type": e.__class__.__name__,
            "message": e.message,
        }
    return None
