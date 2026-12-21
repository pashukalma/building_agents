"""Human in the loop via HumanInputTool and SharedConsoleHumanInputTool."""
import asyncio
import json
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from ...base.tool import AsyncBaseTool, BaseTool
from ...data_structures import ToolCall, ToolCallResult
from ..utils import validate_tool_call_arguments


def _prompt_human(
    prompt: str,
    choices: list[str] | None,
    agent_name: str | None = None,
) -> str:
    """Render a human-input panel and return the operator's response."""
    console = Console()
    title = f"Human Input — {agent_name}" if agent_name else "Human Input"
    console.print(Panel(prompt, title=title, border_style="yellow"))
    if choices:
        return Prompt.ask(">", choices=choices, console=console)
    return Prompt.ask(">", console=console)


class HumanInputTool(BaseTool):
    """A tool that pauses execution to collect input from a human operator.

    The LLM calls this tool when it needs clarification, a decision, or
    additional information that cannot be inferred from the task alone.
    Execution blocks until the human responds.
    """

    @property
    def name(self) -> str:
        """Name of the human-input tool."""
        return "from_scratch__human_input"

    @property
    def description(self) -> str:
        """Description of the human-input tool."""
        return (
            "Ask the human operator a question and wait for their response. "
            "Use this tool when you need clarification or additional "
            "information that is not available from the task context. "
            "Optionally provide a list of choices to constrain the response."
        )

    @property
    def parameters_json_schema(self) -> dict[str, Any]:
        """JSON schema for human input parameters."""
        return {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "The question or prompt to present to the human."
                    ),
                },
                "choices": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional list of valid responses. When provided, "
                        "the human is re-prompted until they enter one of "
                        "the listed values."
                    ),
                },
            },
            "required": ["prompt"],
        }

    def __call__(
        self,
        tool_call: ToolCall,
        *args: Any,
        **kwargs: Any,
    ) -> ToolCallResult:
        """Display a prompt to the human operator and return their response."""
        if validation_error_details := validate_tool_call_arguments(
            tool_call,
            self.parameters_json_schema,
        ):
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content=json.dumps(validation_error_details),
                error=True,
            )

        prompt = tool_call.arguments["prompt"]
        choices: list[str] | None = tool_call.arguments.get("choices")
        try:
            response = _prompt_human(prompt, choices)
        except EOFError:
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content="No input received (stdin closed).",
                error=True,
            )
        except KeyboardInterrupt:
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content="Human declined to provide input (KeyboardInterrupt).",
                error=True,
            )
        return ToolCallResult(
            tool_call_id=tool_call.id_,
            content=response,
        )


class SharedConsoleHumanInputTool(AsyncBaseTool):
    """Async human-input tool safe under concurrent tool execution."""
    # Class-level lock — all instances share one stdin, so one lock
    # suffices. See the class docstring for version-specific binding
    # behaviour.
    _console_lock: asyncio.Lock = asyncio.Lock()

    def __init__(self, agent_name: str | None = None) -> None:
        """Initialize with an optional agent-name label."""
        self.agent_name = agent_name

    @property
    def name(self) -> str:
        """Name of the shared-console human-input tool."""
        return "from_scratch__human_input"

    @property
    def description(self) -> str:
        """Description of the shared-console human-input tool."""
        return (
            "Ask the human operator a question and wait for their response. "
            "Use this tool when you need clarification or additional "
            "information that is not available from the task context. "
            "Optionally provide a list of choices to constrain the response."
        )

    @property
    def parameters_json_schema(self) -> dict[str, Any]:
        """JSON schema for human input parameters."""
        return {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "The question or prompt to present to the human."
                    ),
                },
                "choices": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional list of valid responses. When provided, "
                        "the human is re-prompted until they enter one of "
                        "the listed values."
                    ),
                },
            },
            "required": ["prompt"],
        }

    async def __call__(
        self,
        tool_call: ToolCall,
        *args: Any,
        **kwargs: Any,
    ) -> ToolCallResult:
        """Acquire the console lock, then prompt the human in a thread."""
        if validation_error_details := validate_tool_call_arguments(
            tool_call,
            self.parameters_json_schema,
        ):
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content=json.dumps(validation_error_details),
                error=True,
            )

        prompt = tool_call.arguments["prompt"]
        choices: list[str] | None = tool_call.arguments.get("choices")
        try:
            async with SharedConsoleHumanInputTool._console_lock:
                response = await asyncio.to_thread(
                    _prompt_human,
                    prompt,
                    choices,
                    self.agent_name,
                )
        except EOFError:
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content="No input received (stdin closed).",
                error=True,
            )
        except KeyboardInterrupt:
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content="Human declined to provide input (KeyboardInterrupt).",
                error=True,
            )
        return ToolCallResult(
            tool_call_id=tool_call.id_,
            content=response,
        )
