"""Pydantic Function Tool."""

import inspect
import json
from typing import Any, Callable, Protocol, get_type_hints

from pydantic import BaseModel

from framework.base.tool import AsyncBaseTool, BaseTool
from framework.data_structures import ToolCall, ToolCallResult


class PydanticFunction(Protocol):
    """PydanticFunction Protocol."""

    __name__: str
    __doc__: str | None

    def __call__(self, params: BaseModel, *args: Any, **kwargs: Any) -> Any:
        """Callable interface."""
        ...  # pragma: no cover


class AsyncPydanticFunction(Protocol):
    """Asynchronous PydanticFunction Protocol."""

    __name__: str
    __doc__: str | None

    async def __call__(
        self,
        params: BaseModel,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Asynchronous callable interface."""
        ...  # pragma: no cover


def _validate_pydantic_function(func: Callable) -> type[BaseModel]:
    """Validates func as a proper `PydanticFunction`."""
    sig = inspect.signature(func)
    type_hints = get_type_hints(func)  # resolves forward references

    if "params" not in sig.parameters:
        raise RuntimeError(
            "Validation of `func` failed: Missing `params` argument.",
        )

    if annotation := type_hints.get("params"):
        if not (isinstance(annotation, type) and issubclass(annotation, BaseModel)):
            msg = (
                f"Validation of `func` failed: {annotation} is not"
                " a subclass of `~pydantic.BaseModel`."
            )
            raise RuntimeError(msg)
    else:
        msg = (
            "Validation of `func` failed: `params` argument must have "
            "type annotation."
        )
        raise RuntimeError(msg)

    return annotation


def _format_tool_error(exc: Exception) -> str:
    """Serialize an execution exception into a JSON error payload."""
    return json.dumps(
        {
            "error_type": exc.__class__.__name__,
            "message": f"Internal error while executing tool: {exc}",
        },
    )


class _PydanticFunctionToolBase:
    """Shared metadata and schema properties for Pydantic function tools."""

    func: Callable[..., Any]
    _desc: str | None
    params_mdl: type[BaseModel]

    def __init__(
        self,
        func: Callable[..., Any],
        desc: str | None = None,
    ) -> None:
        """Initialize shared Pydantic function tool attributes."""
        self.func = func
        self._desc = desc
        self.params_mdl = _validate_pydantic_function(func)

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
        return self.params_mdl.model_json_schema()


class PydanticFunctionTool(_PydanticFunctionToolBase, BaseTool):
    """Pydantic function calling tool."""

    def __init__(
        self,
        func: PydanticFunction,
        desc: str | None = None,
    ) -> None:
        """Initialize a PydanticFunctionTool."""
        super().__init__(func, desc)

    def __call__(
        self,
        tool_call: ToolCall,
        *args: Any,
        **kwargs: Any,
    ) -> ToolCallResult:
        """Execute the function tool with a ToolCall."""
        try:
            params = self.params_mdl.model_validate(tool_call.arguments)
            res = self.func(params)
            content = str(res)
            error = False
        except Exception as e:
            content = _format_tool_error(e)
            error = True

        return ToolCallResult(
            tool_call_id=tool_call.id_,
            content=content,
            error=error,
        )


class AsyncPydanticFunctionTool(_PydanticFunctionToolBase, AsyncBaseTool):
    """Async Pydantic function calling tool."""

    def __init__(
        self,
        func: AsyncPydanticFunction,
        desc: str | None = None,
    ) -> None:
        """Initialize an AsyncPydanticFunctionTool."""
        super().__init__(func, desc)

    async def __call__(
        self,
        tool_call: ToolCall,
        *args: Any,
        **kwargs: Any,
    ) -> ToolCallResult:
        """Execute the function tool with a ToolCall."""
        try:
            params = self.params_mdl.model_validate(tool_call.arguments)
            res = await self.func(params)
            content = str(res)
            error = False
        except Exception as e:
            content = _format_tool_error(e)
            error = True

        return ToolCallResult(
            tool_call_id=tool_call.id_,
            content=content,
            error=error,
        )