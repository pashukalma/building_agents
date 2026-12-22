"""Tests for framework.memory_stores.qdrant.store."""

from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest
from qdrant_client import models

from framework.data_structures.agent import Task
from framework.data_structures.memory import Episode, RecallMode
from framework.errors import EpisodeNotFoundError
from framework.memory_stores.qdrant.store import QdrantMemoryStore


class FakeAsyncQdrantClient:
    """In-memory mock matching the AsyncQdrantClient calls used by QdrantMemoryStore."""

    def __init__(self) -> None:
        self.embedding_model_name = "fake-embed"
        self.collections: set[str] = set()
        self.points: dict[str, dict[str, models.PointStruct]] = {}

    def set_model(self, model_name: str) -> None:
        self.embedding_model_name = model_name

    def get_fastembed_vector_params(self) -> dict[str, Any]:
        return {}

    def get_vector_field_name(self) -> str:
        return "dense"

    async def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self.collections

    async def create_collection(self, collection_name: str, **kwargs: Any) -> None:
        self.collections.add(collection_name)
        self.points[collection_name] = {}

    async def create_payload_index(self, **kwargs: Any) -> None:
        return None

    async def upsert(
        self,
        collection_name: str,
        points: list[models.PointStruct],
    ) -> None:
        bucket = self.points[collection_name]
        for pt in points:
            bucket[str(pt.id)] = pt

    async def retrieve(
        self,
        collection_name: str,
        ids: list[str],
    ) -> list[models.Record]:
        bucket = self.points[collection_name]
        return [
            models.Record(id=pt.id, payload=pt.payload)
            for i in ids
            if (pt := bucket.get(i)) is not None
        ]

    async def delete(
        self,
        collection_name: str,
        points_selector: models.PointIdsList,
    ) -> None:
        bucket = self.points[collection_name]
        for pid in points_selector.points:
            bucket.pop(str(pid), None)

    async def count(self, collection_name: str) -> Any:
        return SimpleNamespace(count=len(self.points[collection_name]))

    async def scroll(
        self,
        collection_name: str,
        limit: int,
        order_by: models.OrderBy,
        with_payload: bool = True,
    ) -> tuple[list[models.Record], None]:
        reverse = order_by.direction == models.Direction.DESC
        pts = sorted(
            self.points[collection_name].values(),
            key=lambda p: (p.payload or {})[order_by.key],
            reverse=reverse,
        )[:limit]
        return [models.Record(id=p.id, payload=p.payload) for p in pts], None

    async def query_points(
        self,
        collection_name: str,
        query: models.Document,
        limit: int,
        **kwargs: Any,
    ) -> Any:
        pts = list(self.points[collection_name].values())[:limit]
        return SimpleNamespace(
            points=[
                models.ScoredPoint(
                    id=p.id,
                    version=0,
                    score=1.0,
                    payload=p.payload,
                )
                for p in pts
            ],
        )


def _ep(instruction: str, ts: datetime, id_: str) -> Episode:
    return Episode(
        id_=id_,
        task=Task(instruction=instruction),
        rollout="",
        completed_at=ts,
    )


class TestQdrantMemoryStore:
    @pytest.mark.asyncio
    async def test_write_count_search_and_recent(self) -> None:
        store = QdrantMemoryStore(
            collection_name="test_eps",
            client=FakeAsyncQdrantClient(),  # type: ignore[arg-type]
            max_results=2,
            recall_mode=RecallMode.SEARCH,
        )
        ep1 = _ep("first", datetime(2026, 1, 1, tzinfo=timezone.utc), "id-1")
        ep2 = _ep("second", datetime(2026, 6, 1, tzinfo=timezone.utc), "id-2")
        ep3 = _ep("third", datetime(2026, 12, 1, tzinfo=timezone.utc), "id-3")

        await store.write(ep1)
        await store.write(ep2)
        await store.write(ep3)

        assert await store.count() == 3
        found = await store.recall("any query")
        assert len(found) == 2

        store.recall_mode = RecallMode.RECENT
        recent = await store.recall("")
        assert [e.id_ for e in recent] == ["id-3", "id-2"]

    @pytest.mark.asyncio
    async def test_update_and_delete(self) -> None:
        store = QdrantMemoryStore(client=FakeAsyncQdrantClient())  # type: ignore[arg-type]
        ep = _ep("orig", datetime(2026, 1, 1, tzinfo=timezone.utc), "id-1")
        await store.write(ep)

        updated = ep.model_copy(
            update={"task": Task(id_=ep.task.id_, instruction="edited")},
        )
        await store.update(updated)
        assert (await store.recall(""))[0].task.instruction == "edited"

        await store.delete("id-1")
        assert await store.count() == 0

    @pytest.mark.asyncio
    async def test_update_and_delete_missing_raise(self) -> None:
        store = QdrantMemoryStore(client=FakeAsyncQdrantClient())  # type: ignore[arg-type]
        with pytest.raises(EpisodeNotFoundError):
            await store.delete("nope")
        with pytest.raises(EpisodeNotFoundError):
            await store.update(
                _ep("x", datetime(2026, 1, 1, tzinfo=timezone.utc), "nope"),
            )

    @pytest.mark.asyncio
    async def test_summary_uses_newest_and_oldest(self) -> None:
        store = QdrantMemoryStore(
            collection_name="col",
            client=FakeAsyncQdrantClient(),  # type: ignore[arg-type]
        )
        assert "0 episodes" in await store.summary()

        await store.write(
            _ep("alpha", datetime(2026, 2, 1, tzinfo=timezone.utc), "1"),
        )
        await store.write(
            _ep("omega", datetime(2026, 11, 1, tzinfo=timezone.utc), "2"),
        )
        summary = await store.summary()
        assert "2 episodes | collection=col" in summary
        assert "newest: 2026-11-01 | omega" in summary
        assert "oldest: 2026-02-01 | alpha" in summary