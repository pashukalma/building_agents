"""Tests for framework.a2a.server.streaming_executor."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from a2a.types import TaskState
from a2a.utils.constants import PROTOCOL_VERSION_1_0, TransportProtocol
from a2a.utils.errors import TaskNotFoundError

from framework.a2a.server.streaming_executor import (
    StreamingLLMAgentA2AExecutor,
    build_streaming_agent_card,
)
from framework.data_structures import TaskResult, TaskStep, TaskStepResult


def _make_context(
    *,
    current_task=None,
    message=None,
    user_input: str = "Analyze data",
    task_id: str | None = "task-1",
    context_id: str | None = "ctx-1",
) -> MagicMock:
    ctx = MagicMock()
    ctx.current_task = current_task
    ctx.message = message
    ctx.task_id = task_id
    ctx.context_id = context_id
    ctx.get_user_input.return_value = user_input
    return ctx


def _make_updater() -> MagicMock:
    updater = MagicMock()
    updater.submit = AsyncMock()
    updater.start_work = AsyncMock()
    updater.add_artifact = AsyncMock()
    updater.complete = AsyncMock()
    updater.update_status = AsyncMock()
    updater.cancel = AsyncMock()
    updater.new_agent_message = MagicMock(side_effect=lambda parts: {"parts": parts})
    return updater


class TestBuildStreamingAgentCard:
    def test_builds_streaming_agent_card(self) -> None:
        card = build_streaming_agent_card(
            name="streamer",
            description="Streams step updates",
            url="http://localhost:8001/a2a",
        )
        assert card.name == "streamer"
        assert card.capabilities.streaming is True
        assert card.supported_interfaces[0].protocol_binding == TransportProtocol.JSONRPC
        assert card.supported_interfaces[0].protocol_version == PROTOCOL_VERSION_1_0


class TestStreamingLLMAgentA2AExecutor:
    @pytest.mark.asyncio
    async def test_execute_streams_steps_and_completes(self) -> None:
        fake_task = SimpleNamespace(id="task-s1", context_id="ctx-1")
        ctx = _make_context(current_task=fake_task)
        updater = _make_updater()

        step = TaskStep(task_id="t1", instruction="Step 1")
        step_res = TaskStepResult(task_step_id=step.id_, content="Step 1 output")
        final_res = TaskResult(task_id="t1", content="All done")

        done_flag = False

        async def _complete(res: TaskResult) -> None:
            nonlocal done_flag
            done_flag = True

        handler = MagicMock()
        handler.done.side_effect = lambda: done_flag
        handler.get_next_step = AsyncMock(side_effect=[step, final_res])
        handler.run_step = AsyncMock(return_value=step_res)
        handler.complete = AsyncMock(side_effect=_complete)
        handler.result.return_value = final_res

        agent = MagicMock()
        agent.run_supervised = AsyncMock(return_value=handler)
        executor = StreamingLLMAgentA2AExecutor(agent=agent)

        with (
            patch(
                "framework.a2a.server.streaming_executor.a2a_helpers.new_text_part",
                side_effect=lambda txt: {"text": txt},
            ),
            patch(
                "framework.a2a.server.streaming_executor.TaskUpdater",
                return_value=updater,
            ),
        ):
            await executor.execute(ctx, AsyncMock())

        assert updater.update_status.await_count == 2
        updater.update_status.assert_any_await(
            TaskState.TASK_STATE_WORKING,
            message={"parts": [{"text": "Step 1"}]},
        )
        updater.update_status.assert_any_await(
            TaskState.TASK_STATE_WORKING,
            message={"parts": [{"text": "Step 1 output"}]},
        )
        handler.complete.assert_awaited_once_with(final_res)
        updater.add_artifact.assert_awaited_once_with(
            parts=[{"text": "All done"}],
            name="task_result",
        )
        updater.complete.assert_awaited_once()
        assert "task-s1" not in executor._task_handlers

    @pytest.mark.asyncio
    async def test_execute_missing_message_and_current_task_raises(self) -> None:
        ctx = _make_context(current_task=None, message=None)
        executor = StreamingLLMAgentA2AExecutor(agent=MagicMock())
        with pytest.raises(ValueError, match="missing the user's Message"):
            await executor.execute(ctx, AsyncMock())

    @pytest.mark.asyncio
    async def test_execute_failure_updates_status_to_failed(self) -> None:
        fake_task = SimpleNamespace(id="task-err", context_id="ctx-1")
        ctx = _make_context(current_task=fake_task)
        updater = _make_updater()

        handler = MagicMock()
        handler.done.return_value = False
        handler.get_next_step = AsyncMock(side_effect=RuntimeError("step boom"))

        agent = MagicMock()
        agent.run_supervised = AsyncMock(return_value=handler)
        executor = StreamingLLMAgentA2AExecutor(agent=agent)

        with (
            patch(
                "framework.a2a.server.streaming_executor.a2a_helpers.new_text_part",
                side_effect=lambda txt: {"text": txt},
            ),
            patch(
                "framework.a2a.server.streaming_executor.TaskUpdater",
                return_value=updater,
            ),
        ):
            await executor.execute(ctx, AsyncMock())

        updater.update_status.assert_awaited_once_with(
            TaskState.TASK_STATE_FAILED,
            message={"parts": [{"text": "step boom"}]},
        )
        updater.complete.assert_not_awaited()
        assert "task-err" not in executor._task_handlers

    @pytest.mark.asyncio
    async def test_cancel_missing_ids_unknown_and_in_flight(self) -> None:
        executor = StreamingLLMAgentA2AExecutor(agent=MagicMock())

        with pytest.raises(ValueError, match="task_id or context_id"):
            await executor.cancel(
                _make_context(task_id="t1", context_id=None),
                AsyncMock(),
            )

        with pytest.raises(TaskNotFoundError, match="missing"):
            await executor.cancel(
                _make_context(task_id="missing", context_id="ctx-1"),
                AsyncMock(),
            )

        updater = _make_updater()
        handler = MagicMock()
        handler.done.return_value = False
        executor._task_handlers["task-c"] = handler

        with patch(
            "framework.a2a.server.streaming_executor.TaskUpdater",
            return_value=updater,
        ):
            await executor.cancel(
                _make_context(task_id="task-c", context_id="ctx-1"),
                AsyncMock(),
            )

        updater.cancel.assert_awaited_once()
        handler.cancel.assert_called_once()
        assert "task-c" not in executor._task_handlers