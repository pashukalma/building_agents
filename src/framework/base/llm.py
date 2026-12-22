"""Base LLM Class."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, TypeAlias, TypeVar

from pydantic import BaseModel

from framework.data_structures.llm import ChatMessage, CompleteResult
from framework.data_structures.tool import ToolCallResult

from .tool import Tool

StructuredOutputType = TypeVar("StructuredOutputType", bound=BaseModel)


class BaseLLM(ABC):
    """Abstract Base Class representing a Large Language Model interface."""

    @abstractmethod
    async def complete(
        self,
        prompt: str,
        **kwargs: Any,
    ) -> CompleteResult:
        """Send a raw text prompt to the LLM and return the completion."""

    @abstractmethod
    async def structured_output(
        self,
        prompt: str,
        mdl: type[StructuredOutputType],
        **kwargs: Any,
    ) -> StructuredOutputType:
        """Send a prompt to the LLM and return a validated Pydantic model."""

    @abstractmethod
    async def chat(
        self,
        input: str,
        chat_history: Sequence[ChatMessage] | None = None,
        tools: Sequence[Tool] | None = None,
        **kwargs: Any,
    ) -> tuple[ChatMessage, ChatMessage]:
        """Chat interface accepting history and optional available tools."""

    @abstractmethod
        async def continue_chat_with_tool_results(
            self,
            tool_results: Sequence[ToolCallResult] | None = None,
            chat_history: Sequence[ChatMessage] | None = None,
            tools: Sequence[Tool] | None = None,
            **kwargs: Any,
        ) -> tuple[list[ChatMessage], ChatMessage]:
            """Continue a chat by submitting tool call results."""


LLM: TypeAlias = BaseLLM