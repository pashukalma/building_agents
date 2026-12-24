"""Errors for Qdrant memory store integration."""

from framework.errors.core import LLMAgentsError


class QdrantMemoryStoreError(LLMAgentsError):
    """Base error for all Qdrant memory store exceptions."""

class QdrantPointPayloadError(QdrantMemoryStoreError):
    """Base error for Qdrant point payload problems."""

class QdrantPointPayloadMissingError(QdrantPointPayloadError):
    """Raised when a Qdrant point has no payload (payload is None)."""

class QdrantEpisodeJsonMissingError(QdrantPointPayloadError):
    """Raised when a point payload exists but lacks the episode_json key."""

__all__ = [
    "QdrantMemoryStoreError",
    "QdrantPointPayloadError",
    "QdrantPointPayloadMissingError",
    "QdrantEpisodeJsonMissingError",
]
