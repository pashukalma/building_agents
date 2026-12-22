"""Qdrant data-conversion utilities for episodic memory."""

from datetime import timezone

from qdrant_client import models

from framework.data_structures.memory import Episode
from framework.memory_stores.qdrant.errors import (
    QdrantEpisodeJsonMissingError,
    QdrantPointPayloadMissingError,
)


def episode_to_qdrant_point_struct(
    episode: Episode,
    text: str,
    vector_field: str,
    model_name: str,
) -> models.PointStruct:
    """Convert an episode to a Qdrant PointStruct ready for upsert."""
    completed_at = episode.completed_at
    if completed_at.tzinfo is None:
        completed_at = completed_at.replace(tzinfo=timezone.utc)
    return models.PointStruct(
        id=episode.id_,
        vector={
            vector_field: models.Document(text=text, model=model_name),
        },
        payload={
            "episode_json": episode.model_dump_json(),
            "completed_at": completed_at.timestamp(),
        },
    )


def qdrant_point_to_episode(
    point: models.Record | models.ScoredPoint,
) -> Episode:
    """Convert a Qdrant read point back to an Episode."""
    if point.payload is None:
        raise QdrantPointPayloadMissingError(
            f"Point '{point.id}' has no payload.",
        )
    if "episode_json" not in point.payload:
        raise QdrantEpisodeJsonMissingError(
            f"Point '{point.id}' payload missing 'episode_json' key.",
        )
    return Episode.model_validate_json(point.payload["episode_json"])