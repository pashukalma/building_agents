"""Qdrant-backed episodic memory store."""

from typing import Any, Callable

from qdrant_client import AsyncQdrantClient, models

from framework.base.memory_store import BaseMemoryStore
from framework.data_structures.memory import (
    Episode,
    EpisodeFormatMode,
    RecallMode,
)
from framework.errors import EpisodeNotFoundError
from framework.memory_stores.qdrant.utils import (
    episode_to_qdrant_point_struct,
    qdrant_point_to_episode,
)

DEFAULT_EPISODE_EXCLUDE: set[str] = {"id_", "rollout", "completed_at"}


class QdrantMemoryStore(BaseMemoryStore):
    """Episodic memory store backed by a Qdrant collection."""

    def __init__(  # noqa: PLR0913
        self,
        collection_name: str = "episodes",
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        client: AsyncQdrantClient | None = None,
        max_results: int = 5,
        recall_mode: RecallMode = RecallMode.SEARCH,
        key_fn: Callable[[Episode], str] | None = None,
    ) -> None:
        """Initialize a QdrantMemoryStore."""
        super().__init__(max_results=max_results, recall_mode=recall_mode)
        self._client = client or AsyncQdrantClient(":memory:")
        self._client.set_model(embedding_model)
        self._collection_name = collection_name
        self._collection_ready = False
        self._key_fn: Callable[[Episode], str] = key_fn or (
            lambda ep: ep.format(
                mode=EpisodeFormatMode.CONCAT,
                exclude=DEFAULT_EPISODE_EXCLUDE,
            )
        )

    async def _ensure_collection(self) -> None:
        """Create the Qdrant collection and payload index if they do not exist."""
        if self._collection_ready:
            return
        if not await self._client.collection_exists(self._collection_name):
            await self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=self._client.get_fastembed_vector_params(),
            )
        await self._client.create_payload_index(
            collection_name=self._collection_name,
            field_name="completed_at",
            field_schema=models.PayloadSchemaType.FLOAT,
        )
        self._collection_ready = True

    async def _upsert_episode(self, episode: Episode) -> None:
        """Embed and upsert a single episode into the Qdrant collection."""
        text = self._key_fn(episode)
        await self._client.upsert(
            collection_name=self._collection_name,
            points=[
                episode_to_qdrant_point_struct(
                    episode,
                    text,
                    self._client.get_vector_field_name(),
                    self._client.embedding_model_name,
                ),
            ],
        )

    async def write(self, episode: Episode) -> None:
        """Embed and persist an episode to the Qdrant collection."""
        await self._ensure_collection()
        await self._upsert_episode(episode)

    async def _scroll_by_time(
        self,
        limit: int,
        direction: models.Direction,
    ) -> list[Episode]:
        """Scroll episodes ordered by `completed_at`."""
        await self._ensure_collection()
        points, _ = await self._client.scroll(
            collection_name=self._collection_name,
            with_payload=True,
            limit=limit,
            order_by=models.OrderBy(
                key="completed_at",
                direction=direction,
            ),
        )
        return [qdrant_point_to_episode(p) for p in points]

    async def _read_recent(self, n: int) -> list[Episode]:
        """Return the N most recently recorded episodes."""
        return await self._scroll_by_time(n, models.Direction.DESC)

    async def count(self) -> int:
        """Return the total number of episodes in the store."""
        await self._ensure_collection()
        return int((await self._client.count(self._collection_name)).count)

    async def _point_exists(self, id_: str) -> bool:
        """Return True if a point with ``id_`` exists in the collection."""
        hits = await self._client.retrieve(
            collection_name=self._collection_name,
            ids=[id_],
        )
        return id_ in {h.id for h in hits}

    async def delete(self, id_: str) -> None:
        """Delete an episode by its unique identifier."""
        await self._ensure_collection()
        if not await self._point_exists(id_):
            raise EpisodeNotFoundError(
                f"Episode '{id_}' not found in QdrantMemoryStore.",
            )
        await self._client.delete(
            collection_name=self._collection_name,
            points_selector=models.PointIdsList(points=[id_]),
        )

    async def update(self, episode: Episode) -> None:
        """Replace an existing episode with an updated version."""
        await self._ensure_collection()
        if not await self._point_exists(episode.id_):
            raise EpisodeNotFoundError(
                f"Episode '{episode.id_}' not found in QdrantMemoryStore.",
            )
        await self._upsert_episode(episode)

    async def summary(self) -> str:
        """Return a human-readable summary of the store contents."""
        total = await self.count()
        lines = [
            f"QdrantMemoryStore: {total} episodes"
            f" | collection={self._collection_name}",
        ]
        if total > 0:
            newest = (await self._scroll_by_time(1, models.Direction.DESC))[0]
            oldest = (await self._scroll_by_time(1, models.Direction.ASC))[0]
            lines.append(
                f"  newest: {str(newest.completed_at)[:19]}"
                f" | {newest.task.instruction[:60]}",
            )
            lines.append(
                f"  oldest: {str(oldest.completed_at)[:19]}"
                f" | {oldest.task.instruction[:60]}",
            )
        return "\n".join(lines)

    async def _search(
        self,
        query: str,
        **kwargs: Any,
    ) -> list[Episode]:
        """Return the top max_results episodes most similar to query."""
        await self._ensure_collection()
        similar_points = (
            await self._client.query_points(
                collection_name=self._collection_name,
                query=models.Document(
                    text=query,
                    model=self._client.embedding_model_name,
                ),
                using=self._client.get_vector_field_name(),
                limit=self.max_results,
                with_payload=True,
                **kwargs,
            )
        ).points
        return [qdrant_point_to_episode(p) for p in similar_points]