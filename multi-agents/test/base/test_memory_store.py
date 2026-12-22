"""Tests for framework.base.memory_store."""

from typing import Any

import pytest

from framework.base.memory_store import BaseMemoryStore
from framework.data_structures.agent import Task
from framework.data_structures.memory import Episode, RecallMode


def _ep(instruction: str) -> Episode:
    return Episode(task=Task(instruction=instruction), rollout="")


class _StubMemoryStore(BaseMemoryStore):
    def __init__(
        self,
        episodes: list[Episode] | None = None,
        max_results: int = 2,
        recall_mode: RecallMode = RecallMode.SEARCH,
    ) -> None:
        super().__init__(max_results=max_results, recall_mode=recall_mode)
        self.episodes = list(episodes or [])
        self.last_recent_n: int | None = None
        self.last_search_query: str | None = None
        self.last_search_kwargs: dict[str, Any] = {}

    async def write(self, episode: Episode) -> None:
        self.episodes.append(episode)

    async def _read_recent(self, n: int) -> list[Episode]:
        self.last_recent_n = n
        return self.episodes

    async def _search(self, query: str, **kwargs: Any) -> list[Episode]:
        self.last_search_query = query
        self.last_search_kwargs = kwargs
        return self.episodes

    async def delete(self, id_: str) -> None:
        self.episodes = [e for e in self.episodes if e.id_ != id_]

    async def update(self, episode: Episode) -> None:
        pass

    async def count(self) -> int:
        return len(self.episodes)

    async def summary(self) -> str:
        return f"Stub: {len(self.episodes)}"


class TestBaseMemoryStore:
    def test_cannot_instantiate_abstract_class(self) -> None:
        with pytest.raises(TypeError):
            BaseMemoryStore()  # type: ignore[abstract]

    def test_default_init_values(self) -> None:
        store = _StubMemoryStore()
        assert store.max_results == 2
        assert store.recall_mode == RecallMode.SEARCH

    @pytest.mark.asyncio
    async def test_recall_dispatches_to_recent_mode(self) -> None:
        store = _StubMemoryStore(
            episodes=[_ep("a"), _ep("b")],
            max_results=2,
            recall_mode=RecallMode.RECENT,
        )
        results = await store.recall("ignored")
        assert len(results) == 2
        assert store.last_recent_n == 2
        assert store.last_search_query is None

    @pytest.mark.asyncio
    async def test_recall_dispatches_to_search_mode_with_kwargs(self) -> None:
        store = _StubMemoryStore(
            episodes=[_ep("a")],
            max_results=5,
            recall_mode=RecallMode.SEARCH,
        )
        results = await store.recall("find me", score_threshold=0.7)
        assert len(results) == 1
        assert store.last_search_query == "find me"
        assert store.last_search_kwargs == {"score_threshold": 0.7}

    @pytest.mark.asyncio
    async def test_recall_warns_and_truncates_when_exceeding_max_results(
        self,
    ) -> None:
        store = _StubMemoryStore(
            episodes=[_ep("1"), _ep("2"), _ep("3")],
            max_results=2,
            recall_mode=RecallMode.SEARCH,
        )
        with pytest.warns(UserWarning, match="truncating to 2"):
            results = await store.recall("all")
        assert len(results) == 2
        assert [e.task.instruction for e in results] == ["1", "2"]