"""Tests for framework.memory_stores.json."""

from datetime import datetime, timezone
from pathlib import Path

import pytest

from framework.data_structures.agent import Task, TaskResult
from framework.data_structures.memory import Episode, RecallMode
from framework.errors import EpisodeNotFoundError
from framework.memory_stores.json import JSONMemoryStore


def _make_episode(
    instruction: str,
    completed_at: datetime | None = None,
    id_: str | None = None,
) -> Episode:
    task = Task(instruction=instruction)
    kwargs: dict = {
        "task": task,
        "rollout": f"rollout for {instruction}",
        "result": TaskResult(task_id=task.id_, content=f"done: {instruction}"),
    }
    if completed_at is not None:
        kwargs["completed_at"] = completed_at
    if id_ is not None:
        kwargs["id_"] = id_
    return Episode(**kwargs)


class TestJSONMemoryStore:
    @pytest.mark.asyncio
    async def test_write_creates_missing_parent_dir_and_persists(
        self,
        tmp_path: Path,
    ) -> None:
        store_dir = tmp_path / "nested" / "memory"
        store = JSONMemoryStore(dir=store_dir, filename="ep.jsonl")
        ep = _make_episode("Save unicode: café 🚀")

        await store.write(ep)

        assert (store_dir / "ep.jsonl").is_file()
        assert await store.count() == 1

        reloaded = JSONMemoryStore(dir=store_dir, filename="ep.jsonl")
        assert await reloaded.count() == 1
        recent = await reloaded.recall("anything")
        assert len(recent) == 1
        assert recent[0].id_ == ep.id_
        assert recent[0].task.instruction == "Save unicode: café 🚀"

    @pytest.mark.asyncio
    async def test_read_recent_sorts_mixed_naive_and_aware_timestamps(
        self,
        tmp_path: Path,
    ) -> None:
        store = JSONMemoryStore(dir=tmp_path, max_results=2, recall_mode=RecallMode.RECENT)
        ep_oldest = _make_episode(
            "oldest",
            completed_at=datetime(2026, 1, 1, 12, 0, 0),  # naive
        )
        ep_middle = _make_episode(
            "middle",
            completed_at=datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc),
        )
        ep_newest = _make_episode(
            "newest",
            completed_at=datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc),
        )

        await store.write(ep_middle)
        await store.write(ep_oldest)
        await store.write(ep_newest)

        recent = await store.recall("ignored in RECENT mode")
        assert [ep.task.instruction for ep in recent] == ["newest", "middle"]

    @pytest.mark.asyncio
    async def test_update_and_reload(self, tmp_path: Path) -> None:
        store = JSONMemoryStore(dir=tmp_path)
        ep = _make_episode("original", id_="ep-1")
        await store.write(ep)

        updated = ep.model_copy(
            update={"task": Task(id_=ep.task.id_, instruction="updated")},
        )
        await store.update(updated)

        reloaded = JSONMemoryStore(dir=tmp_path)
        recent = await reloaded.recall("")
        assert len(recent) == 1
        assert recent[0].task.instruction == "updated"

    @pytest.mark.asyncio
    async def test_update_missing_raises(self, tmp_path: Path) -> None:
        store = JSONMemoryStore(dir=tmp_path)
        with pytest.raises(EpisodeNotFoundError):
            await store.update(_make_episode("ghost", id_="missing"))

    @pytest.mark.asyncio
    async def test_delete_and_reload(self, tmp_path: Path) -> None:
        store = JSONMemoryStore(dir=tmp_path)
        ep1 = _make_episode("first", id_="ep-1")
        ep2 = _make_episode("second", id_="ep-2")
        await store.write(ep1)
        await store.write(ep2)

        await store.delete("ep-1")
        assert await store.count() == 1

        reloaded = JSONMemoryStore(dir=tmp_path)
        assert await reloaded.count() == 1
        assert (await reloaded.recall(""))[0].id_ == "ep-2"

    @pytest.mark.asyncio
    async def test_delete_missing_raises(self, tmp_path: Path) -> None:
        store = JSONMemoryStore(dir=tmp_path)
        with pytest.raises(EpisodeNotFoundError):
            await store.delete("does-not-exist")

    @pytest.mark.asyncio
    async def test_summary_empty_and_populated(self, tmp_path: Path) -> None:
        store = JSONMemoryStore(dir=tmp_path)
        assert "0 episodes" in await store.summary()

        await store.write(
            _make_episode("first task", datetime(2026, 1, 1, tzinfo=timezone.utc)),
        )
        await store.write(
            _make_episode("latest task", datetime(2026, 12, 1, tzinfo=timezone.utc)),
        )
        text = await store.summary()
        assert "2 episodes" in text
        assert "newest: 2026-12-01" in text
        assert "latest task" in text
        assert "oldest: 2026-01-01" in text
        assert "first task" in text

    @pytest.mark.asyncio
    async def test_search_mode_raises_not_implemented(self, tmp_path: Path) -> None:
        store = JSONMemoryStore(dir=tmp_path, recall_mode=RecallMode.SEARCH)
        with pytest.raises(NotImplementedError):
            await store.recall("similarity query")