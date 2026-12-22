"""Tests for framework.a2a.server.executor."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from a2a.types import TaskState
from a2a.utils.constants import PROTOCOL_VERSION_1_0, TransportProtocol
from a2a.utils.errors import TaskNotFoundError

from framework.a2a.server.executor import (
    LLMAgentA2AExecutor,
    build_agent_card,
)
from framework.data_structures import TaskResult


def _make_context(
    *,
    current_task=None,
    message=None,
    user_input: str = "Summarize report",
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


class TestBuildAgentCard:
    def test_builds_non_streaming_agent_card(self) -> None:
        card = build_agent_card(
            name="helper",
            description="Assists with tasks",
            url="http://localhost:8000/a2a",
            version="1.2.3",
        )
        assert card.name == "helper"
        assert card.description == "Assists with tasks"
        assert card.version == "1.2.3"
        assert card.capabilities.streaming is False
        assert card.default_input_modes == ["text/plain"]
        assert card.default_output_modes == ["text/plain"]
        assert len(card.supported_interfaces) == 1
        iface = card.supported_interfaces[0]
        assert iface.url == "http://localhost:8000/a2a"
        assert iface.protocol_binding == TransportProtocol.JSONRPC
        assert iface.protocol_version == PROTOCOL_VERSION_1_0


class TestLLMAgentA2AExecutor:
    @pytest.mark.asyncio
    async def test_execute_creates_task_runs_agent_and_completes(self) -> None:
        fake_task = SimpleNamespace(id="task-1", context_id="ctx-1")
        ctx = _make_context(current_task=None, message=MagicMock())
        event_queue = AsyncMock()
        updater = _make_updater()

        future: asyncio.Future[TaskResult] = asyncio.get_running_loop().create_future()
        future.set_result(TaskResult(task_id="t1", content="Final answer"))

        agent = MagicMock()
        agent.run.return_value = future
        executor = LLMAgentA2AExecutor(agent=agent)

        with (
            patch(
                "framework.a2a.server.executor.a2a_helpers.new_task_from_user_message",
                return_value=fake_task,
            ),
            patch(
                "framework.a2a.server.executor.a2a_helpers.new_text_part",
                side_effect=lambda txt: {"text": txt},
            ),
            patch(
                "framework.a2a.server.executor.TaskUpdater",
                return_value=updater,
            ),
        ):
            await executor.execute(ctx, event_queue)

        event_queue.enqueue_event.assert_awaited_once_with(fake_task)
        updater.submit.assert_awaited_once()
        updater.start_work.assert_awaited_once()
        updater.add_artifact.assert_awaited_once_with(
            parts=[{"text": "Final answer"}],
            name="task_result",
        )
        updater.complete.assert_awaited_once()
        assert "task-1" not in executor._task_handlers

    @pytest.mark.asyncio
    async def test_execute_missing_message_and_current_task_raises(self) -> None:
        ctx = _make_context(current_task=None, message=None)
        executor = LLMAgentA2AExecutor(agent=MagicMock())
        with pytest.raises(ValueError, match="missing the user's Message"):
            await executor.execute(ctx, AsyncMock())

    @pytest.mark.asyncio
    async def test_execute_failure_updates_status_to_failed(self) -> None:
        fake_task = SimpleNamespace(id="task-err", context_id="ctx-1")
        ctx = _make_context(current_task=fake_task)
        updater = _make_updater()

        future: asyncio.Future[TaskResult] = asyncio.get_running_loop().create_future()
        future.set_exception(RuntimeError("agent exploded"))

        agent = MagicMock()
        agent.run.return_value = future
        executor = LLMAgentA2AExecutor(agent=agent)

        with (
            patch(
                "framework.a2a.server.executor.a2a_helpers.new_text_part",
                side_effect=lambda txt: {"text": txt},
            ),
            patch(
                "framework.a2a.server.executor.TaskUpdater",
                return_value=updater,
            ),
        ):
            await executor.execute(ctx, AsyncMock())

        updater.update_status.assert_awaited_once_with(
            TaskState.TASK_STATE_FAILED,
            message={"parts": [{"text": "agent exploded"}]},
        )
        updater.complete.assert_not_awaited()
        assert "task-err" not in executor._task_handlers

    @pytest.mark.asyncio
    async def test_cancel_missing_ids_raises(self) -> None:
        ctx = _make_context(task_id=None, context_id="ctx-1")
        executor = LLMAgentA2AExecutor(agent=MagicMock())
        with pytest.raises(ValueError, match="task_id or context_id"):
            await executor.cancel(ctx, AsyncMock())

    @pytest.mark.asyncio
    async def test_cancel_unknown_task_raises_not_found(self) -> None:
        ctx = _make_context(task_id="ghost", context_id="ctx-1")
        executor = LLMAgentA2AExecutor(agent=MagicMock())
        with pytest.raises(TaskNotFoundError, match="ghost"):
            await executor.cancel(ctx, AsyncMock())

    @pytest.mark.asyncio
    async def test_cancel_in_flight_task_and_background_task(self) -> None:
        ctx = _make_context(task_id="task-cancel", context_id="ctx-1")
        updater = _make_updater()

        bg_task = asyncio.create_task(asyncio.sleep(10))
        handler = MagicMock()
        handler._background_task = bg_task
        handler.background_task = bg_task
        handler.done.return_value = False

        executor = LLMAgentA2AExecutor(agent=MagicMock())
        executor._task_handlers["task-cancel"] = handler

        with patch(
            "framework.a2a.server.executor.TaskUpdater",
            return_value=updater,
        ):
            await executor.cancel(ctx, AsyncMock())

        updater.cancel.assert_awaited_once()
        assert bg_task.cancelled()
        handler.cancel.assert_called_once()
        assert "task-cancel" not in executor._task_handlers