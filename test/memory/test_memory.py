"""Tests for framework.memory.memory."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from framework.data_structures import Task
from framework.data_structures.memory import Episode
from framework.memory.memory import Memory


def _make_episode(
    instruction: str = "Check logs",
    metadata: dict[str, str] | None = None,
) -> Episode:
    return Episode(
        task=Task(instruction=instruction),
        rollout="step 1",
        metadata=metadata or {},
    )


def _make_store() -> MagicMock:
    store = MagicMock()
    store.recall = AsyncMock(return_value=[])
    store.write = AsyncMock()
    store.summary = AsyncMock(return_value="FakeStore: 0 episodes")
    store.delete = AsyncMock()
    store.update = AsyncMock()
    return store


class TestMemory:
    @pytest.mark.asyncio
    async def test_recall_returns_empty_string_when_no_episodes(self) -> None:
        store = _make_store()
        store.recall.return_value = []
        mem = Memory(store=store)

        result = await mem.recall(Task(instruction="find past work"))

        assert result == ""
        store.recall.assert_awaited_once_with("find past work")

    @pytest.mark.asyncio
    async def test_recall_joins_formatted_episodes(self) -> None:
        ep1 = _make_episode("first")
        ep2 = _make_episode("second")
        store = _make_store()
        store.recall.return_value = [ep1, ep2]
        mem = Memory(store=store)

        result = await mem.recall(Task(instruction="query"))

        assert result == f"{ep1}\n{ep2}"

    @pytest.mark.asyncio
    async def test_record_runs_sync_and_async_metadata_fns_without_mutating_original(
        self,
    ) -> None:
        store = _make_store()

        def _sync_tag(ep: Episode) -> str:
            return f"sync:{ep.task.instruction}"

        async def _async_tag(ep: Episode) -> str:
            return f"async:{ep.task.instruction}"

        mem = Memory(
            store=store,
            metadata_fns={"sync_key": _sync_tag, "async_key": _async_tag},
        )
        original = _make_episode("deploy", metadata={"existing": "yes"})

        await mem.record(original)

        # Original episode metadata must not be mutated
        assert original.metadata == {"existing": "yes"}

        store.write.assert_awaited_once()
        written_ep: Episode = store.write.call_args.args[0]
        assert written_ep.metadata == {
            "existing": "yes",
            "sync_key": "sync:deploy",
            "async_key": "async:deploy",
        }

    @pytest.mark.asyncio
    async def test_summary_with_and_without_metadata_fns(self) -> None:
        store = _make_store()
        store.summary.return_value = "FakeStore: 2 episodes"

        mem_empty = Memory(store=store)
        assert await mem_empty.summary() == (
            "FakeStore: 2 episodes\n  metadata_fns: none"
        )

        mem_with_fns = Memory(
            store=store,
            metadata_fns={"tag": lambda ep: "v", "reflection": lambda ep: "r"},
        )
        assert await mem_with_fns.summary() == (
            "FakeStore: 2 episodes\n  metadata_fns: tag, reflection"
        )

    @pytest.mark.asyncio
    async def test_delete_and_update_delegate_to_store(self) -> None:
        store = _make_store()
        mem = Memory(store=store)
        ep = _make_episode("update me")

        await mem.delete("ep-123")
        await mem.update(ep)

        store.delete.assert_awaited_once_with("ep-123")
        store.update.assert_awaited_once_with(ep)