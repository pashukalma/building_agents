"""StreamingLLMAgentA2AExecutor — streaming variant of LLMAgentA2AExecutor."""

from typing import Any

import a2a.helpers as a2a_helpers
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentCardSignature,
    AgentInterface,
    AgentProvider,
    AgentSkill,
    SecurityRequirement,
    SecurityScheme,
    TaskState,
)
from a2a.utils.constants import PROTOCOL_VERSION_1_0, TransportProtocol
from a2a.utils.errors import TaskNotFoundError

from framework.agent.llm_agent import LLMAgent
from framework.data_structures import Task, TaskResult, TaskStep


class StreamingLLMAgentA2AExecutor(AgentExecutor):
    """A2A executor that streams intermediate step updates."""

    def __init__(self, agent: LLMAgent) -> None:
        """Initialize the streaming executor with an ``LLMAgent`` instance."""
        self.agent = agent
        self._task_handlers: dict[str, Any] = {}

    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """Execute an inbound A2A request, streaming step status updates."""
        if context.current_task:
            a2a_task = context.current_task
        else:
            if context.message is None:
                raise ValueError("RequestContext is missing the user's Message.")
            a2a_task = a2a_helpers.new_task_from_user_message(context.message)
            await event_queue.enqueue_event(a2a_task)

        updater = TaskUpdater(event_queue, a2a_task.id, a2a_task.context_id)
        await updater.submit()
        await updater.start_work()

        instruction = context.get_user_input()
        task_handler = await self.agent.run_supervised(
            Task(instruction=instruction),
        )
        self._task_handlers[a2a_task.id] = task_handler
        try:
            step_result = None
            while not task_handler.done():
                next_step = await task_handler.get_next_step(step_result)
                match next_step:
                    case TaskStep():
                        await updater.update_status(
                            TaskState.TASK_STATE_WORKING,
                            message=updater.new_agent_message(
                                [a2a_helpers.new_text_part(next_step.instruction)],
                            ),
                        )
                        step_result = await task_handler.run_step(next_step)
                        await updater.update_status(
                            TaskState.TASK_STATE_WORKING,
                            message=updater.new_agent_message(
                                [a2a_helpers.new_text_part(step_result.content)],
                            ),
                        )
                    case TaskResult():
                        await task_handler.complete(next_step)
        except Exception as e:
            await updater.update_status(
                TaskState.TASK_STATE_FAILED,
                message=updater.new_agent_message(
                    [a2a_helpers.new_text_part(str(e))],
                ),
            )
            return
        finally:
            self._task_handlers.pop(a2a_task.id, None)

        result = task_handler.result()
        await updater.add_artifact(
            parts=[a2a_helpers.new_text_part(result.content)],
            name="task_result",
        )
        await updater.complete()

    async def cancel(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """Cancel an in-flight streaming A2A task."""
        if context.task_id is None or context.context_id is None:
            raise ValueError(
                "RequestContext is missing a task_id or context_id.",
            )
        task_handler = self._task_handlers.pop(context.task_id, None)
        if task_handler is None:
            raise TaskNotFoundError(
                f"No in-flight task found for id '{context.task_id}'.",
            )

        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        await updater.cancel()
        if not task_handler.done():
            task_handler.cancel()


def build_streaming_agent_card(
    name: str,
    description: str,
    url: str,
    version: str = "0.1.0",
    skills: list[AgentSkill] | None = None,
    provider: AgentProvider | None = None,
    documentation_url: str | None = None,
    security_schemes: dict[str, SecurityScheme] | None = None,
    security_requirements: list[SecurityRequirement] | None = None,
    signatures: list[AgentCardSignature] | None = None,
    icon_url: str | None = None,
) -> AgentCard:
    """Build a streaming A2A ``AgentCard``."""
    return AgentCard(
        supported_interfaces=[
            AgentInterface(
                url=url,
                protocol_binding=TransportProtocol.JSONRPC,
                protocol_version=PROTOCOL_VERSION_1_0,
            ),
        ],
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        capabilities=AgentCapabilities(streaming=True),
        name=name,
        description=description,
        version=version,
        skills=skills or [],
        provider=provider,
        documentation_url=documentation_url,
        security_schemes=security_schemes,
        security_requirements=security_requirements,
        signatures=signatures,
        icon_url=icon_url,
    )