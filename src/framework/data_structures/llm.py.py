''' Data Structure for LLM Interactions '''
from enum import Enum
from pydantic import BaseModel, ConfigDict
from typing_extensions import Self
from .tool import ToolCall, ToolCallResult

class ChatRole(str, Enum):
    """
    Roles defining actors inside a single chat thread conversation sequence.
    """
    USER = 'user'
    ASSISTANT = 'assistant'
    SYSTEM = 'system'
    TOOL = 'tool'

class ChatMessage(BaseModel):
    """
    hat message data model. Represents a single message inside an interactive chat thread.

    Attributes:
        role (ChatRole): The role responsible for sending the message.
        content (str): Text payload of the message.
        tool_calls (list[ToolCall] | None): List of external function calls generated during processing.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)
    role: ChatRole
    content: str
    tool_calls: list[ToolCall] | None = None

    @classmethod
    def from_tool_call_result(cls, tool_call_result: ToolCallResult) -> Self:
      """
      Factory method to generate a tool-typed ChatMessage from execution results. Create a ChatMessage from a ToolCallResult

      Args:
          tool_call_result (ToolCallResult): The output from executing a previous tool-call instruction.

      Returns:
          ChatMessage: Properly initialized tool message holding JSON content payloads.
      """
      return cls(
          role=ChatRole.TOOL,
          content=tool_call_result.model_dump_json(indent=4),
      )

class CompleteResult(BaseModel):
    """
    Wrapper structure returning completion outcomes along with prompts utilized.

    Attributes:
        response (str): The raw text feedback string produced by the LLM model.
        prompt (str): The original constructed instruction prompts.
    """
    response: str
    prompt: str