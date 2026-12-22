"""Tests for framework.memory_stores.qdrant.errors."""

from framework.errors.core import LLMAgentsFromScratchError
from framework.memory_stores.qdrant.errors import (
    QdrantEpisodeJsonMissingError,
    QdrantMemoryStoreError,
    QdrantPointPayloadError,
    QdrantPointPayloadMissingError,
)


class TestQdrantErrorHierarchy:
    def test_base_inherits_from_framework_error(self) -> None:
        assert issubclass(QdrantMemoryStoreError, LLMAgentsFromScratchError)

    def test_payload_error_hierarchy(self) -> None:
        assert issubclass(QdrantPointPayloadError, QdrantMemoryStoreError)
        assert issubclass(QdrantPointPayloadMissingError, QdrantPointPayloadError)
        assert issubclass(QdrantEpisodeJsonMissingError, QdrantPointPayloadError)

    def test_can_raise_and_catch_by_base(self) -> None:
        err = QdrantPointPayloadMissingError("missing payload")
        assert isinstance(err, QdrantMemoryStoreError)
        assert str(err) == "missing payload"