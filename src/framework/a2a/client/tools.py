"""UseA2AAgentTool — dispatches a task to a named A2A peer agent."""

import json
from typing import Any

from framework.base.tool import AsyncBaseTool
from framework.data_structures import ToolCall, ToolCallResult
from framework.tools.utils import validate_tool_call_arguments

from .spec import A2AAgentSpec


class UseA2AAgentTool(AsyncBaseTool):
    """Async tool that dispatches a task to a registered A2A peer agent."""

    def __init__(self, a2a_agents_registry: dict[str, A2AAgentSpec]) -> None:
        """Initialize with a registry of A2A peer agents."""
        self._a2a_agents_registry = a2a_agents_registry

    @property
    def name(self) -> str:
        """Name of the A2A peer dispatch tool."""
        return "from_scratch__use_a2a_agent"

    @property
    def description(self) -> str:
        """Description of the A2A peer dispatch tool."""
        return (
            "Dispatch a task to a named A2A peer agent and return its "
            "result. Only call this tool with a peer name from the "
            "<available_a2a_agents> catalog."
        )

    @property
    def parameters_json_schema(self) -> dict[str, Any]:
        """JSON schema for tool parameters."""
        name_schema: dict[str, Any] = {
            "type": "string",
            "description": "Name of the A2A peer agent to dispatch the task to.",
        }
        if self._a2a_agents_registry:
            name_schema["enum"] = sorted(self._a2a_agents_registry)

        return {
            "type": "object",
            "properties": {
                "name": name_schema,
                "task": {
                    "type": "string",
                    "description": (
                        "The task instruction for the peer agent, or "
                        "the requested information if resuming a task "
                        "that returned input_required."
                    ),
                },
                "task_id": {
                    "type": "string",
                    "description": (
                        "Optional remote task id to resume, echoed back "
                        "from a prior input_required result. Omit to "
                        "start a new task."
                    ),
                },
            },
            "required": ["name", "task"],
        }

    async def __call__(
        self,
        tool_call: ToolCall,
        *args: Any,
        **kwargs: Any,
    ) -> ToolCallResult:
        """Dispatch a task to the named A2A peer and return its result."""
        if validation_error_details := validate_tool_call_arguments(
            tool_call,
            self.parameters_json_schema,
        ):
            return ToolCallResult(
                tool_call_id=tool_call.id,
                error="Validation failed",
                content=json.dumps(validation_error_details),
            )

        agent_name: str = tool_call.arguments["name"]
        task_instruction: str = tool_call.arguments["task"]
        # task_id = tool_call.arguments.get("task_id")
        # spec = self._a2a_agents_registry[agent_name]

        return ToolCallResult(
            tool_call_id=tool_call.id,
            error=None,
            content=(
                f"Simulated peer call to {agent_name} "
                f"with instruction: {task_instruction}"
            ),
        )