"""Tests for framework.memory_store.qdrant.errors."""

from framework.errors.core import LLMAgentsError
from framework.memory_store.qdrant.errors import (
    QdrantEpisodeJsonMissingError,
    QdrantMemoryStoreError,
    QdrantPointPayloadError,
    QdrantPointPayloadMissingError,
)


class TestQdrantErrorHierarchy:
    def test_base_inherits_from_framework_error(self) -> None:
        assert issubclass(QdrantMemoryStoreError, LLMAgentsError)

    def test_payload_error_hierarchy(self) -> None:
        assert issubclass(QdrantPointPayloadError, QdrantMemoryStoreError)
        assert issubclass(QdrantPointPayloadMissingError, QdrantPointPayloadError)
        assert issubclass(QdrantEpisodeJsonMissingError, QdrantPointPayloadError)

    def test_can_raise_and_catch_by_base(self) -> None:
        err = QdrantPointPayloadMissingError("missing payload")
        assert isinstance(err, QdrantMemoryStoreError)
        assert str(err) == "missing payload"