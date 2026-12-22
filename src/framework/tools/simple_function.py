"""Simple Function Tool."""

import inspect
import json
from typing import Any, Awaitable, Callable, get_type_hints

from framework.base.tool import AsyncBaseTool, BaseTool
from framework.data_structures import ToolCall, ToolCallResult
from framework.tools.utils import validate_tool_call_arguments


def function_signature_to_json_schema(func: Callable) -> dict[str, Any]:
    """Turn a function signature into a JSON schema."""
    sig = inspect.signature(func)
    type_hints = get_type_hints(func)  # resolves forward references
    python_to_json_schema_type = {
        str: "string",
        int: "integer",
        float: "number",
        dict: "object",
        list: "array",
        type(None): "null",
        bool: "boolean",
        tuple: "array",
        bytes: "string",
        set: "array",
    }

    properties = {}
    required = []
    for param in sig.parameters.values():
        # skip args and kwargs
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue

        # get type annotations
        annotation = type_hints.get(param.name, param.annotation)

        # get json schema
        if annotation in python_to_json_schema_type:
            this_params_json_schema = {
                "type": python_to_json_schema_type[annotation],
            }
        else:
            # fallback schema, that accepts everything
            this_params_json_schema = {}
        properties[param.name] = this_params_json_schema

        # check if param is required
        if param.default is inspect.Parameter.empty:
            required.append(param.name)

    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }


def _format_tool_error(exc: Exception) -> str:
    """Serialize an execution exception into a JSON error payload."""
    return json.dumps(
        {
            "error_type": exc.__class__.__name__,
            "message": f"Internal error while executing tool: {exc}",
        },
    )


class _SimpleFunctionToolBase:
    """Shared metadata and schema properties for simple function tools."""

    func: Callable[..., Any]
    _desc: str | None

    def __init__(
        self,
        func: Callable[..., Any],
        desc: str | None = None,
    ) -> None:
        """Initialize shared simple function tool attributes."""
        self.func = func
        self._desc = desc

    @property
    def name(self) -> str:
        """Name of function tool."""
        return self.func.__name__

    @property
    def description(self) -> str:
        """Description of what this function tool does."""
        return self._desc or self.func.__doc__ or f"Tool for {self.func.__name__}"

    @property
    def parameters_json_schema(self) -> dict[str, Any]:
        """JSON schema for tool parameters."""
        return function_signature_to_json_schema(self.func)


class SimpleFunctionTool(_SimpleFunctionToolBase, BaseTool):
    """Simple function calling tool.

    Turn a Python function into a tool for an LLM. Uses manual validation for
    JSON schema.
    """

    def __init__(
        self,
        func: Callable[..., Any],
        desc: str | None = None,
    ) -> None:
        """Initialize a SimpleFunctionTool."""
        super().__init__(func, desc)

    def __call__(
        self,
        tool_call: ToolCall,
        *args: Any,
        **kwargs: Any,
    ) -> ToolCallResult:
        """Execute the function tool with a ToolCall."""
        if validation_error_details := validate_tool_call_arguments(
            tool_call,
            self.parameters_json_schema,
        ):
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content=json.dumps(validation_error_details),
                error=True,
            )

        try:
            res = self.func(**tool_call.arguments)
        except Exception as e:
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content=_format_tool_error(e),
                error=True,
            )

        return ToolCallResult(
            tool_call_id=tool_call.id_,
            content=str(res),
            error=False,
        )


class AsyncSimpleFunctionTool(_SimpleFunctionToolBase, AsyncBaseTool):
    """Async simple function calling tool.

    Turn a Python function into a tool for an LLM. Uses manual validation for
    JSON schema.
    """

    def __init__(
        self,
        func: Callable[..., Awaitable[Any]],
        desc: str | None = None,
    ) -> None:
        """Initialize an AsyncSimpleFunctionTool.

        Args:
            func (Callable[..., Awaitable[Any]]): Async function.
            desc (str | None, optional): Description of the function.
                Defaults to None.
        """
        super().__init__(func, desc)

    async def __call__(
        self,
        tool_call: ToolCall,
        *args: Any,
        **kwargs: Any,
    ) -> ToolCallResult:
        """Asynchronously execute the function tool with a ToolCall."""
        if validation_error_details := validate_tool_call_arguments(
            tool_call,
            self.parameters_json_schema,
        ):
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content=json.dumps(validation_error_details),
                error=True,
            )

        try:
            res = await self.func(**tool_call.arguments)
        except Exception as e:
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content=_format_tool_error(e),
                error=True,
            )

        return ToolCallResult(
            tool_call_id=tool_call.id_,
            content=str(res),
            error=False,
        )