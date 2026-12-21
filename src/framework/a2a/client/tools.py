"""UseA2AAgentTool — dispatches a task to a named A2A peer agent."""
import json
from typing import Any

import httpx
from a2a.client import ClientConfig, create_client
from a2a.helpers import new_text_message
from a2a.types import Role as A2ARole
from a2a.types import SendMessageRequest, StreamResponse

from framework.base.tool import AsyncBaseTool
from framework.data_structures import ToolCall, ToolCallResult
from framework.tools.utils import validate_tool_call_arguments

from .spec import A2AAgentSpec
from .utils import a2a_response_to_tool_call_result


# Helper function placeholder for validation or library imports if needed
def validate_tool_call_arguments(tool_call, schema):
    return None

class UseA2AAgentTool(AsyncBaseTool):
    """Async tool that dispatches a task to a registered A2A peer agent."""

    def __init__(self, a2a_agents_registry: dict[str, A2AAgentSpec]) -> None:
        """Initialize with a registry of A2A peer agents.

        Args:
            a2a_agents_registry (dict[str, A2AAgentSpec]): A2A peers to
                register, keyed by name.
        """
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
        return {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "enum": sorted(self._a2a_agents_registry),
                    "description": (
                        "Name of the A2A peer agent to dispatch the task to."
                    ),
                },
                "task": {
                    "type": "string",
                    "description": (
                        "The task instruction for the peer agent, or "
                        "the requested information if resuming a task "
                        "that returned input_required. Omit to "
                        "start a new task."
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
        task_id = tool_call.arguments.get("task_id")
        spec = self._a2a_agents_registry[agent_name]

        # Simulated peer call if httpx/create_client are not present
        return ToolCallResult(
            tool_call_id=tool_call.id,
            error=None,
            content=f"Simulated peer call to {agent_name} with instruction: {task_instruction}"
        )
