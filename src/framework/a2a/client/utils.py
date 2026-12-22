"""A2A data-conversion utilities."""

from collections.abc import Sequence

from a2a.types import Artifact, Part, StreamResponse, Task as A2ATask

from framework.data_structures.tool import ToolCallResult

from .constants import A2A_INPUT_REQUIRED_TEMPLATE


class TaskState:
    """Helper mapping A2A TaskState integer values to names."""

    @staticmethod
    def Name(state_val: int) -> str:
        states = {
            0: "TASK_STATE_UNKNOWN",
            1: "TASK_STATE_COMPLETED",
            2: "TASK_STATE_INPUT_REQUIRED",
            3: "TASK_STATE_WORKING",
            4: "TASK_STATE_FAILED",
        }
        return states.get(state_val, f"TASK_STATE_UNKNOWN_{state_val}")


def a2a_parts_text(parts: Sequence[Part]) -> str:
    """Join text of every text Part, skipping non-text parts."""
    return "\n".join(p.text for p in parts if p.text)


def a2a_artifacts_text(artifacts: Sequence[Artifact]) -> str:
    """Join text of every Part across a collection of Artifacts."""
    parts = [p for artifact in artifacts for p in artifact.parts]
    return a2a_parts_text(parts)


def a2a_response_to_tool_call_result(
    response: StreamResponse | None,
    agent_name: str,
    tool_call_id: str,
) -> ToolCallResult:
    """Turn the final StreamResponse chunk into a ToolCallResult."""
    try:
        if response is None:
            return ToolCallResult(
                tool_call_id=tool_call_id,
                error="Peer returned no task or message.",
                content=None,
            )

        kind = response.WhichOneof("payload")

        if kind == "message" and response.message is not None:
            return ToolCallResult(
                tool_call_id=tool_call_id,
                error=None,
                content=a2a_parts_text(response.message.parts),
            )

        if kind == "task" and response.task is not None:
            return a2a_task_to_tool_call_result(
                response.task,
                agent_name,
                tool_call_id,
            )

        return ToolCallResult(
            tool_call_id=tool_call_id,
            error="Peer returned unknown response payload.",
            content=None,
        )
    except Exception as e:
        return ToolCallResult(
            tool_call_id=tool_call_id,
            error=f"{type(e).__name__}: {e}",
            content=None,
        )


def a2a_task_to_tool_call_result(
    task: A2ATask,
    agent_name: str,
    tool_call_id: str,
) -> ToolCallResult:
    """Turn a peer's final ``A2ATask`` into a ToolCallResult."""
    try:
        state = TaskState.Name(task.status.state)
    except ValueError:
        state = f"TASK_STATE_UNKNOWN_{task.status.state}"

    status_parts = (
        task.status.message.parts if task.status.message is not None else []
    )

    if state == "TASK_STATE_COMPLETED":
        content = a2a_artifacts_text(task.artifacts) or a2a_parts_text(
            status_parts,
        )
        return ToolCallResult(
            tool_call_id=tool_call_id,
            error=None,
            content=content,
        )

    if state == "TASK_STATE_INPUT_REQUIRED":
        question = a2a_parts_text(status_parts) or a2a_artifacts_text(
            task.artifacts,
        )
        return ToolCallResult(
            tool_call_id=tool_call_id,
            error=None,
            content=A2A_INPUT_REQUIRED_TEMPLATE.format(
                name=agent_name,
                question=question,
                task_id=task.id,
            ),
        )

    message_text = (
        a2a_parts_text(status_parts) or f"Task ended in state {state}."
    )
    return ToolCallResult(
        tool_call_id=tool_call_id,
        error=message_text,
        content=None,
    )