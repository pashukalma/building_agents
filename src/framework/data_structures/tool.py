"""Data Structures for Tools."""

from typing import Any
import uuid

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    """Represents a request to call a specific tool with defined arguments."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    tool_name: str
    arguments: dict[str, Any]


class ToolCallResult(BaseModel):
    """Represents the execution result of a single ToolCall."""

    tool_call_id: str
    tool_name: str | None = None
    content: Any | None = None
    error: str | None = None