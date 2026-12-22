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
    """Offline mock implementing the AsyncQdrantClient surface used by QdrantMemoryStore."""

    def __init__(self, *, pre_existing_collections: set[str] | None = None) -> None:
        self.embedding_model_name = "fake-embed"
        self.collections: set[str] = set(pre_existing_collections or set())
        self.points: dict[str, dict[str, models.PointStruct]] = {
            c: {} for c in self.collections
        }
        self.create_collection_calls = 0
        self.create_payload_index_calls = 0
        self.last_upsert_text: str | None = None
        self.last_query_kwargs: dict[str, Any] = {}

    def set_model(self, model_name: str) -> None:
        self.embedding_model_name = model_name

    def get_fastembed_vector_params(self) -> dict[str, Any]:
        return {}

    def get_vector_field_name(self) -> str:
        return "dense"

    async def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self.collections

    async def create_collection(self, collection_name: str, **kwargs: Any) -> None:
        self.create_collection_calls += 1
        self.collections.add(collection_name)
        self.points[collection_name] = {}

    async def create_payload_index(self, **kwargs: Any) -> None:
        self.create_payload_index_calls += 1

    async def upsert(
        self,
        collection_name: str,
        points: list[models.PointStruct],
    ) -> None:
        bucket = self.points[collection_name]
        for pt in points:
            bucket[str(pt.id)] = pt
            if isinstance(pt.vector, dict):
                doc = pt.vector.get("dense")
                if isinstance(doc, models.Document):
                    self.last_upsert_text = doc.text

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
        self.last_query_kwargs = {"query": query, "limit": limit, **kwargs}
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


def _ep(instruction: str, ts: datetime, id_: str, rollout: str = "secret") -> Episode:
    return Episode(
        id_=id_,
        task=Task(instruction=instruction),
        rollout=rollout,
        completed_at=ts,
    )


class TestQdrantMemoryStore:
    @pytest.mark.asyncio
    async def test_ensure_collection_runs_once_and_creates_index(self) -> None:
        client = FakeAsyncQdrantClient()
        store = QdrantMemoryStore(collection_name="eps", client=client)  # type: ignore[arg-type]

        await store.count()
        await store.count()

        assert client.create_collection_calls == 1
        assert client.create_payload_index_calls == 1

    @pytest.mark.asyncio
    async def test_ensure_collection_skips_create_if_already_exists(self) -> None:
        client = FakeAsyncQdrantClient(pre_existing_collections={"eps"})
        store = QdrantMemoryStore(collection_name="eps", client=client)  # type: ignore[arg-type]

        await store.count()

        assert client.create_collection_calls == 0
        assert client.create_payload_index_calls == 1

    @pytest.mark.asyncio
    async def test_default_key_fn_excludes_id_rollout_and_completed_at(self) -> None:
        client = FakeAsyncQdrantClient()
        store = QdrantMemoryStore(client=client)  # type: ignore[arg-type]

        ep = _ep(
            "Find docs",
            datetime(2026, 1, 1, tzinfo=timezone.utc),
            "unique-id-999",
            rollout="private-rollout-text",
        )
        await store.write(ep)

        assert client.last_upsert_text is not None
        assert "Find docs" in client.last_upsert_text
        assert "unique-id-999" not in client.last_upsert_text
        assert "private-rollout-text" not in client.last_upsert_text

    @pytest.mark.asyncio
    async def test_custom_key_fn_is_used(self) -> None:
        client = FakeAsyncQdrantClient()
        store = QdrantMemoryStore(
            client=client,  # type: ignore[arg-type]
            key_fn=lambda ep: f"CUSTOM::{ep.task.instruction}",
        )
        await store.write(_ep("hello", datetime(2026, 1, 1, tzinfo=timezone.utc), "1"))
        assert client.last_upsert_text == "CUSTOM::hello"

    @pytest.mark.asyncio
    async def test_write_search_and_recent_recall(self) -> None:
        client = FakeAsyncQdrantClient()
        store = QdrantMemoryStore(
            collection_name="test_eps",
            client=client,  # type: ignore[arg-type]
            max_results=2,
            recall_mode=RecallMode.SEARCH,
        )
        await store.write(_ep("first", datetime(2026, 1, 1, tzinfo=timezone.utc), "1"))
        await store.write(_ep("second", datetime(2026, 6, 1, tzinfo=timezone.utc), "2"))
        await store.write(_ep("third", datetime(2026, 12, 1, tzinfo=timezone.utc), "3"))

        assert await store.count() == 3

        found = await store.recall("some query", score_threshold=0.5)
        assert len(found) == 2
        assert client.last_query_kwargs["score_threshold"] == 0.5

        store.recall_mode = RecallMode.RECENT
        recent = await store.recall("ignored")
        assert [e.id_ for e in recent] == ["3", "2"]

    @pytest.mark.asyncio
    async def test_update_and_delete(self) -> None:
        client = FakeAsyncQdrantClient()
        store = QdrantMemoryStore(client=client)  # type: ignore[arg-type]
        ep = _ep("orig", datetime(2026, 1, 1, tzinfo=timezone.utc), "ep-1")
        await store.write(ep)

        updated = ep.model_copy(
            update={"task": Task(id_=ep.task.id_, instruction="edited")},
        )
        await store.update(updated)
        assert (await store.recall(""))[0].task.instruction == "edited"

        await store.delete("ep-1")
        assert await store.count() == 0

    @pytest.mark.asyncio
    async def test_update_and_delete_missing_raise(self) -> None:
        client = FakeAsyncQdrantClient()
        store = QdrantMemoryStore(client=client)  # type: ignore[arg-type]

        with pytest.raises(EpisodeNotFoundError, match="missing"):
            await store.delete("missing")
        with pytest.raises(EpisodeNotFoundError, match="missing"):
            await store.update(
                _ep("ghost", datetime(2026, 1, 1, tzinfo=timezone.utc), "missing"),
            )

    @pytest.mark.asyncio
    async def test_summary_empty_and_populated(self) -> None:
        client = FakeAsyncQdrantClient()
        store = QdrantMemoryStore(collection_name="col", client=client)  # type: ignore[arg-type]

        assert "0 episodes | collection=col" in await store.summary()

        await store.write(_ep("alpha", datetime(2026, 2, 1, tzinfo=timezone.utc), "1"))
        await store.write(_ep("omega", datetime(2026, 11, 1, tzinfo=timezone.utc), "2"))

        summary = await store.summary()
        assert "2 episodes | collection=col" in summary
        assert "newest: 2026-11-01 | omega" in summary
        assert "oldest: 2026-02-01 | alpha" in summary