''' Data Structures for Tools '''
import uuid
from typing import Any
from pydantic import BaseModel, Field

class ToolCall(BaseModel):
    """
    Represents a request to call a specific tool with defined arguments.

    Attributes:
        id (str): The unique identifier of the tool call, automatically generated as a UUID string.
        tool_name (str): The name of the tool to be executed.
        arguments (dict[str, Any]): The key-value pairs of parameters passed to the tool.
    """
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    tool_name: str
    arguments: dict[str, Any]

class ToolCallResult(BaseModel):
    """
    Represents the execution result of a single ToolCall.

    Attributes:
        tool_call_id (str): The unique ID of the associated tool call that generated this result.
        content (Any | None): The output payload returned by the tool, if any.
        error (str | None): A string explaining the error or failure if the execution failed, otherwise None.
    """
    tool_call_id: str
    content: Any | None = None
    error: str | None = None