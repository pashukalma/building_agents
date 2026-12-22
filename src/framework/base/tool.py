"""Base Tool Class."""

from abc import ABC, abstractmethod
from typing import Any, TypeAlias

from framework.data_structures.tool import ToolCall, ToolCallResult


class _ToolMetadataBase(ABC):
    """Shared abstract metadata properties for sync and async tools."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the unique name of the tool."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Return a detailed description of what the tool does."""

    @property
    @abstractmethod
    def parameters_json_schema(self) -> dict[str, Any]:
        """Return the JSON Schema defining the expected parameters."""


class BaseTool(_ToolMetadataBase):
    """Abstract Base Class for all synchronous executable tools."""

    @abstractmethod
    def __call__(
        self,
        tool_call: ToolCall,
        *args: Any,
        **kwargs: Any,
    ) -> ToolCallResult:
        """Execute the tool with the arguments in ``tool_call``."""


class AsyncBaseTool(_ToolMetadataBase):
    """Abstract Base Class for all asynchronous executable tools."""

    @abstractmethod
    async def __call__(
        self,
        tool_call: ToolCall,
        *args: Any,
        **kwargs: Any,
    ) -> ToolCallResult:
        """Asynchronously execute the tool with the arguments in ``tool_call``."""


Tool: TypeAlias = BaseTool | AsyncBaseTool