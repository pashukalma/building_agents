''' Base Tool Class '''
from abc import ABC, abstractmethod
from typing import Any, TypeAlias

from framework.data_structures.tool import (ToolCall, ToolCallResult)

class BaseTool(ABC):
    """
    Abstract Base Class for all synchronous executable tools on the platform.
    """
    @property
    @abstractmethod
    def name(self) -> str:
        """
        Returns the unique name of the tool.
        """
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """
        Returns a detailed description of what the tool does and its behavior.
        """
        pass

    @property
    @abstractmethod
    def parameters_json_schema(self) -> dict[str, Any]:
        """
        Returns the JSON Schema defining the expected parameters for this tool.
        """
        pass

    @abstractmethod
    def __call__(
        self,
        tool_call: ToolCall,
        *args: Any,
        **kwargs: Any
    ) -> ToolCallResult:
        """
        Executes the tool with the arguments provided in the ToolCall object.

        Args:
            tool_call (ToolCall): The tool call execution payload containing the arguments.

        Returns:
            ToolCallResult: The outcome result of the execution.
        """
        pass

class AsyncBaseTool(ABC):
    """
    Abstract Base Class for all asynchronous executable tools on the platform.
    """
    @property
    @abstractmethod
    def name(self) -> str:
        """
        Returns the unique name of the tool.
        """
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """
        Returns a detailed description of what the tool does and its behavior.
        """
        pass

    @property
    @abstractmethod
    def parameters_json_schema(self) -> dict[str, Any]:
        """
        Returns the JSON Schema defining the expected parameters for this tool.
        """
        pass

    @abstractmethod
    async def __call__(
        self,
        tool_call: ToolCall,
        *args: Any,
        **kwargs: Any
    ) -> ToolCallResult:
        """
        Executes the tool asynchronously with the arguments provided in the ToolCall object.

        Args:
            tool_call (ToolCall): The tool call execution payload containing the arguments.

        Returns:
            ToolCallResult: The outcome result of the asynchronous execution.
        """
        pass

Tool: TypeAlias = BaseTool | AsyncBaseTool