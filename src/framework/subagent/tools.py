"""UseSubAgentTool — dispatches a task to a named subagent."""

import json
from typing import Any

from framework.base.tool import AsyncBaseTool
from framework.data_structures import (Task, ToolCall, ToolCallResult)
from framework.logger import current_subagent_name
from framework.tools.utils import validate_tool_call_arguments

from .spec import SubAgentSpec

class UseSubAgentTool(AsyncBaseTool):
    """Async tool that dispatches a task to a registered subagent."""

    def __init__(self, subagents_registry: dict[str, SubAgentSpec]) -> None:
        """Initialize with a registry of subagents."""
        self._subagents_registry = subagents_registry

    @property
    def name(self) -> str:
        """Name of the subagent dispatch tool."""
        return "from_scratch__use_subagent"

    @property
    def description(self) -> str:
        """Description of the subagent dispatch tool."""
        return (
            "Dispatch a task to a named subagent and return its result. "
            "Only call this tool with a subagent name from the "
            "<available_subagents> catalog."
        )

    @property
    def parameters_json_schema(self) -> dict[str, Any]:
        """JSON schema for tool parameters."""
        return {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "enum": sorted(self._subagents_registry),
                    "description": (
                        "Name of the subagent to dispatch the task to."
                    ),
                },
                "task": {
                    "type": "string",
                    "description": "The task instruction for the subagent.",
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
        """Dispatch a task to the named subagent and return its result."""
        if validation_error_details := validate_tool_call_arguments(
            tool_call,
            self.parameters_json_schema,
        ):
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                error=True,
                content=json.dumps(validation_error_details),
            )

        subagent_name: str = tool_call.arguments["name"]
        task_instruction: str = tool_call.arguments["task"]
        # Schema validation above already constrains `name` to this exact
        # registry, so this should never raise KeyError under normal
        # circumstances.
        spec = self._subagents_registry[subagent_name]
        token = current_subagent_name.set(subagent_name)
        try:
            agent = await spec.builder.build()
            result = await agent.run(
                Task(instruction=task_instruction),
                max_steps=spec.max_steps,
                skills_scopes=spec.skills_scopes,
                explicit_only_skills=spec.explicit_only_skills,
            )
        except Exception as e:
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                error=True,
                content=json.dumps(
                    {
                        "error_type": type(e).__name__,
                        "subagent": subagent_name,
                        "message": str(e),
                    },
                ),
            )
        finally:
            current_subagent_name.reset(token)

        return ToolCallResult(
            tool_call_id=tool_call.id_,
            error=False,
            content=result.content,
        )
