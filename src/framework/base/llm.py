''' Base LLM Class '''
from abc import ABC, abstractmethod
from typing import Any, Sequence, TypeVar, TypeAlias
from pydantic import BaseModel

from framework.data_structures.llm import ChatMessage, CompleteResult, ToolCallResult
from .tool import Tool

StructuredOutputType = TypeVar('StructuredOutputType', bound=BaseModel)

class BaseLLM(ABC):
    """
    Abstract Base Class representing a Large Language Model interface.
    """

    @abstractmethod
    async def complete(
        self,
        prompt: str,
        **kwargs: Any) -> CompleteResult:
        """
        Sends a raw text prompt to the LLM and returns the structured completion.
        """
        pass

    @abstractmethod
    async def structured_output(
        self,
        prompt: str,
        mdl: type[StructuredOutputType],
        **kwargs: Any) -> StructuredOutputType:
        """
        Sends a sequence of structured chat messages to the LLM and returns the completion.
        """
        pass

    @abstractmethod
    async def chat(
        self,
        input: str,
        chat_history: Sequence[ChatMessage] | None = None,
        tools: Sequence[Tool] | None = None,
        **kwargs: Any) -> tuple[ChatMessage, ChatMessage]:
        """
        Chat interface accepting structured messages and list of possible tools.
        """
        pass

    @abstractmethod
    async def continue_chat_with_tool_results(
        self,
        tool_results: Sequence[ToolCallResult] | None = None,
        chat_history: Sequence[ChatMessage] | None = None,
        tools: Sequence[Tool] | None = None,
        **kwargs: Any
    ) -> tuple[ChatMessage, ChatMessage]:
        """
        Continue a chat by submitting tool call results.
        """
        pass

LLM: TypeAlias = BaseLLM